# How data flows

This document is a companion to `ARCHITECTURE.md`. That document shows what
the blocks are. This document shows when things happen. It covers the bus
handshake cycle by cycle, one full inference run, and the cycle sequence of
the hardest bug in the project.

A timing diagram shows signals as horizontal lines. Time runs left to right.
Vertical lines mark clock cycles. A high line means the signal is 1. A low
line means it is 0. To read one, find the cycle where two signals are both
high at the same time.

---

## 1. The TL-UL handshake

One rule governs every transfer on the bus. Data moves only in a cycle
where `valid` and `ready` are both high. The sender raises `valid` and holds
its data steady. The receiver raises `ready` once it can accept the data.
Neither side may assume the other is watching. Once `valid` is high, the
sender must not change or withdraw its data until the transfer happens.

![Timing diagram of a TL-UL request and response. The request handshakes in cycle 3 when a_valid and a_ready are both high; the response handshakes in cycle 6 when d_valid and d_ready are both high. In cycle 5, d_valid is high but d_ready is low, and a compliant device holds the response.](../img/tlul_handshake.svg)

*Cycle 3: the request goes through. Both a_valid and a_ready are high. Cycle
5: the device offers its response, but the receiver is not ready. A
compliant device would keep offering the response. Cycle 6: the response
goes through. The platform's cache does not behave this way. It drops the
response after cycle 5 instead of holding it. This is the "d_ready defect".
The accelerator's retry timer exists to survive it.*

The three fixed bugs each broke this picture in a different way.

- **Request mux (bug 1).** The CPU saw `a_ready` go high from a block that
  was never going to accept the request. Cycle 3 looked like a transfer to
  the CPU. Nothing on the other side recorded it. No response could ever
  arrive.
- **d_ready defect (worked around, not fixed).** The device raises
  `d_valid` for exactly one cycle and never checks whether the receiver is
  ready. If the receiver is busy that one cycle, the response is gone.
- **Write-back (bug 2).** The handshake itself was correct. The data on the
  write-back was one cycle old. A handshake diagram cannot show this bug.
  Section 4 below shows it.

---

## 2. One inference, end to end

This is the wall-clock view of one session on the board, at a 50 MHz
clock. The weight load takes about 68 seconds and happens once per
session. The last board measurement (round thirty-four, `PERFORMANCE.md`
§6) gives 1.417 s per frame for the demo image and 1.386 s for the road
image. Round thirty-five, the drain overlap, is not yet measured on the
board.

![Timeline of one session: the weight load over JTAG takes about 68 seconds, once per session. Then each frame takes about 1.4 seconds: patch embedding 0.19 s, twelve transformer blocks 0.76 s, DPT head 0.48 s. Image in 0.27 s, depth map out 0.36 s. Inside one block, almost every step runs on the accelerator; the CPU computes per-row parameters and runs the attention's 82 divisions per head.](../img/inference_timeline.svg)

*The phase times come from the progress marks of one board run
(`build/dav2/board_check.log`, 71.4 Mcycles per frame). The JTAG weight
load takes up most of the wall clock. It is a one-time setup cost, not
something every frame pays. Inside a frame, almost every operation runs on
the accelerator. The CPU computes small per-row and per-tensor parameters
between the jobs. In round thirty-three the block was busy for 53.6 of
the 72.4 Mcycles of a frame.*

Terms used above:

- **Patch embedding.** The first layer. It cuts the image into 14x14
  patches and turns each patch into a 384-number vector.
- **Transformer block.** The repeated unit of a vision transformer. It has
  self-attention, where each patch looks at every other patch, followed by
  an MLP, a two-layer network applied to each patch. There are twelve
  blocks, run one after another.
- **qkv / proj / fc1 / fc2.** The four matrix multiplies in one block.
- **DPT head.** The decoder. It turns the transformer's features back into
  a full-resolution depth map.
- **LayerNorm, GELU, softmax.** Element-wise normalisation and activation
  functions. Each one is cheap per element, but there are millions of
  elements. The element-wise part of each now runs in accelerator jobs.
  The CPU computes only the per-row values in fixed point: LayerNorm's
  mean and 1/√variance per token, and the softmax's one division per
  query.

---

## 3. The whole computation, step by step

One picture shows every operation of one frame in the order they run. The
numbers go from 1 to 35; some steps have parts a, b and c. Each box names
an operation. It also lists the tensors it reads (R) and writes (W), with
their shapes. The box colour shows where it runs: blue for the CPU, orange
for the accelerator, grey for the PC. A tag under each box names the
memory region it used. See the memory map in `ARCHITECTURE.md` section 3.

This section describes the fixed engine in `dav2_engine.c`. It runs when
the host loads no graph file. A graph file (`dav2_graph.c`) runs the same
kinds of jobs, in the order the file gives.

Most of the computation is a straight chain. Each step needs the output of
the step before it. A few parts can run at the same time or in any order,
and the picture marks those with fork and join bars.

- **Solid orange bars** mark work that truly runs at the same time. The
  figure marks one such place: inside every accelerator job. Three engines
  run together there. A read engine keeps up to eight requests in flight.
  128 lanes, with two multipliers each, do the arithmetic. A write engine
  keeps up to eight writes waiting for acknowledgement. Because of this
  overlap, the block moved one bus word every 1.5 cycles on the board in
  round thirty-three. With one read in flight it needed 8.3 cycles.
- **Dashed grey bars** mark work that does not depend on other work at the
  same stage, so it could run in parallel. Today it still runs one piece
  after another. Examples: the six attention heads and the four DPT
  feature levels.
- The CPU and the accelerator overlap where the work allows it. The last
  job of an operation can be left running while the CPU does work that
  does not need its result. The DPT head's interpolations and adds are
  producers: the CPU prepares the next rows while the block runs a
  convolution tile on the rows that already exist. The feature tap's
  LayerNorm runs in the accelerator waits of the next block. Most steps
  still need the previous result, so most of the frame stays a chain. See
  `PERFORMANCE.md` section 5, round four, and section 6, rounds twenty-one
  to twenty-six.

![Every computation of one frame in order: 35 numbered operations with the tensors they read and write and the memory they live in; fork/join bars for parallel and independent work](../img/computation.svg)

*Steps 7 to 21 repeat for each of the twelve transformer blocks. Steps 9 to
13 repeat for each of the six heads inside a block. "GEMM + requant" always
means the same pattern: the accelerator multiplies two matrices and its
range unit keeps the output range, the CPU turns that range into one
output scale, and a requantisation job derives each row's parameters and
produces int16 output.*

### Step by step, in plain words

**Input**

| Step | What happens |
|---|---|
| 1 | The host resizes the photo to 126x126 pixels. It normalises the pixels and converts them to int16. It sends the result to the board over JTAG in 0.27 seconds. |
| 2 | The accelerator reads the 81 patches of 14x14 pixels straight from the image (gather mode, stride 14). No patch matrix is written to memory. |

**Patch embedding**

| Step | What happens |
|---|---|
| 3 | GEMM. Each patch becomes a 384-number vector, by multiplying it with the patch-embedding weights. The 81 patches fit in one accelerator tile. |
| 4 | The CPU computes one output scale from the range that the accelerator's range unit reported. |
| 5 | The accelerator's requantisation job derives each channel's parameters and produces the embedded patches as int16. |
| 6 | The CPU builds the 82-token sequence as int32. It adds a learned class token, then adds a learned position to each of the 81 patches. One requantisation job turns the tokens into int16. It also writes each token's extremes and sums, which the first LayerNorm needs. The result is the matrix that every transformer block updates. |

**Transformer encoder (steps 7 to 21 repeat for each of the 12 blocks)**

| Step | What happens |
|---|---|
| 7 | LayerNorm 1. The CPU computes each token's mean and 1/√variance in fixed point. It takes the sums from the job that last wrote x. The LayerNorm job then runs in two phases. Phase A computes z = (x − mean)/std at a common 14-bit scale and reports the largest output value. The CPU computes the output scale from it. Phase B applies γ and β per channel, scales, saturates and writes the result token by token. |
| 8 | GEMM + requant. The block's qkv weights produce query, key and value vectors for all 6 attention heads at once. |
| 9 to 13 | Attention, repeated for each of the 6 heads. See the table below. Heads do not depend on each other, but run one after another today. |
| 14 | GEMM + requant. The combined attention output is projected back to 384 dimensions. |
| 15 | Residual add. The block's output is added to its input, so information is not lost. This runs inside step 14's requantisation job, on the accelerator, and updates the token matrix in place. The job also writes each token's extremes and sums for step 16. |
| 16 | LayerNorm 2, the same as step 7. |
| 17 | GEMM + requant. The MLP's first layer expands the data from 384 to 1536 dimensions. |
| 18 | GELU. A smooth activation function, applied to each element inside step 17's requantisation job. The job's lookup table holds 257 points of GELU and interpolates linearly between them. |
| 19 | GEMM + requant. The MLP's second layer compresses the data back to 384 dimensions. |
| 20 | Residual add, the same as step 15, inside step 19's requantisation job. The result feeds the next block's step 7. |
| 21 | After blocks 3, 6, 9 and 12 only: a normalised copy of the data is saved as one of the four feature maps the decoder needs. The CPU computes it in the accelerator waits of the next block. |

*Attention, steps 9 to 13, once per head.* The query, key and value vectors
are int16. The accelerator multiplies them with int16 weights (`CTRL.w16`),
so each product runs once and the result is exact. A bitstream without
int16 weights falls back to an older path. That path splits q and v into
two int8 halves and runs each multiply twice.

| Step | What happens |
|---|---|
| 9 | A transposition job writes this head's value vectors as v^T. The query and key vectors stay in place in the qkv tensor. |
| 10 | One GEMM with int16 weights computes the attention scores S = k · q. The block shifts q to 11 bits as it reads it (`CTRL.wsh`). S goes to the on-chip result RAM. Its row statistics give each query's largest score. |
| 11a | Softmax, exponential. A requantisation job reads S from the result RAM. Its lookup table turns each score into 2^((s − smax)·c) in Q15. It writes the transposed probabilities P^T and each query's sum. |
| 11b | The CPU computes one reciprocal per query, 82 divisions per head. |
| 11c | Softmax, normalisation. A job multiplies each probability by its query's reciprocal and transposes back to P. Each row of P now sums to 2^15. |
| 12 | One more GEMM with int16 weights combines the probabilities with the value vectors. The result goes to the result RAM. |
| 13 | A requantisation job rounds the result to the value scale (a shift by 15) and writes it straight into this head's columns of the context tensor. No division is needed, because the probabilities are already divided by their sum. |

**DPT decoder**

Steps 22 to 25 build four feature maps, one per level. Steps 26 to 29 fuse
them together.

The four feature maps from step 21 are all 9x9 grids of 384 values. Steps
22 to 25 bring them to four resolutions: 36x36, 18x18, 9x9 and 5x5. The
decoder then combines them, starting from the coarsest.

| Step | What happens |
|---|---|
| 22 to 25 | One step per feature level. Each level does not depend on the others, but they run one after another today. A 1x1 convolution reduces the number of channels. A resize brings the result to the level's target resolution: a transposed convolution (GEMM, then a scatter on the CPU), no change, or a stride-2 convolution. A 3x3 convolution then refines it. For every 3x3 convolution the accelerator gathers the pixel neighbourhoods from the image itself (gather mode), then multiplies and requantises. A 1x1 convolution needs no gathering. |
| 26 to 29 | Strictly sequential, from the coarsest level to the finest. Each step refines the previous level's output with a residual conv unit: ReLU, 3x3 convolution, ReLU, 3x3 convolution, add. The first ReLU runs in the gather; the second ReLU and the add run in the requantisation job. The step adds the current level's own feature map (an add job, `CTRL.vadd`), upsamples to the next level's size and projects the result with a 1x1 convolution. |

Every bilinear upsampling runs on the accelerator in two parts. A
horizontal job (`CTRL.hlerp`) makes each output row's pixels from one
source row. A vertical job (`CTRL.lerp`) mixes two such rows. The CPU only
builds the small table of source pixels and weights.

**Output**

| Step | What happens |
|---|---|
| 30 | A 3x3 convolution reduces 64 channels to 32. |
| 31 | Bilinear upsampling on the accelerator, from 72x72 to the full 126x126. |
| 32 | Another 3x3 convolution at 32 channels, followed by a ReLU. |
| 33 | A final 1x1 convolution reduces 32 channels to one, the depth channel, followed by a ReLU. |
| 34 | The CPU writes the int16 depth map and its scale (m, sh) to DDR3 and raises the done flag. |
| 35 | The host reads the depth map over JTAG. This takes 0.36 seconds. The host converts it to float, saves it and renders it next to the PyTorch reference. |

One frame runs 2,378 accelerator jobs in total (counted by the accelerator
emulator on the current code, demo image). The board counted 2,370 in
round thirty-three. Each weight matrix is read from DDR3 once, because
every activation tile of the encoder fits in one 128-row tile. The frame
uses about 7 MB (6.94 MB) of the 64 MB arena at peak. The last frame
measured on the board took 1.417 s at 50 MHz (round thirty-four).

### The same frame as a process

The figure below shows the same frame from a different angle. Section 3's
figure above shows what is computed. This figure shows who does it and
where the data goes. It uses four lanes: PC, CPU, accelerator, and memory.

![One frame, start to finish: PC, CPU, accelerator and memory lanes, steps numbered 1–8, the transformer block and attention expanded, GEMM and requantisation expanded underneath](../img/flow.svg)

Steps 1 and 2 happen once per session, at boot and weight load. Steps 3 to 8
repeat once per image. Step 5, one transformer block, and its sub-step 5c,
one attention head, are expanded into their own numbered rows. "GEMM" and
"requant" boxes point to the A and B expansions at the bottom. Those two
expansions apply everywhere a "GEMM" or "requant" box appears above.

| Step | Who | What happens |
|---|---|---|
| 1 | Host | Loads the 25 MB weight blob over JTAG at 0.37 MB/s. This happens once per session and takes about 68 seconds. The host checks a few words afterward to confirm the load worked. |
| 2 | CPU | Boots, sets up DDR3, and runs one accelerator self-test per block feature against the CPU (25 on the current bitstream). A failed test switches off only that feature. It also prints a short microbenchmark of the core. Then it waits for the host's go flag. |
| 3 | Host | Sends one image, which takes 0.27 seconds, and raises the "run a frame" flag. |
| 4 | CPU and accelerator | Patch embedding: gathered GEMM and requant. The CPU then adds position embeddings and the class token, and one requantisation job turns the tokens into int16. |
| 5 | CPU and accelerator | One transformer block. Its sub-steps run in this order: LayerNorm, qkv GEMM, six attention heads, projection GEMM, residual add, LayerNorm, MLP up GEMM, GELU, MLP down GEMM, residual add, and, on blocks 3, 6, 9 and 12, the feature tap. The residual adds and GELU run inside the requantisation job of the GEMM before them. While the last job of each operation runs, the CPU carries on with the work that does not need its result. |
| 6 | CPU and accelerator | The DPT head. Four feature levels each get a 1x1 convolution, a resize, and a 3x3 convolution. The levels are then fused from coarsest to finest with residual conv units, add jobs, upsampling and 1x1 convolutions. A final chain of 3x3 convolution, upsample, 3x3 convolution and 1x1 convolution produces the depth map. Every 3x3 convolution gathers its patches on the accelerator (gather mode), then multiplies and requantises. The ReLUs and the adds in the residual conv units run in the gather or in the requantisation job. The upsamplings run as interpolation jobs. |
| 7 | CPU | Writes the depth map to its DDR3 result slot, prints timing information, and raises the done flag. |
| 8 | Host | Reads the result over JTAG, which takes 0.36 seconds, saves it, and compares it against the host build. Then it loops back to step 3 for the next image. |

**A. One GEMM on the accelerator.** This is what every "GEMM" box above
means.

| Step | What happens |
|---|---|
| A1 | The CPU programs the job's registers: the A, W and C addresses and strides, K, M, the row count, and S_ADDR for statistics. It then sets CTRL.start. For the last job of an operation it may carry on with independent work and collect the job later; otherwise it polls STATUS. |
| A2 | The accelerator loads a 128-row tile of A into on-chip RAM. Up to 8 reads stay in flight, using a reorder buffer. If a response is lost, it is re-issued automatically. In gather mode the block reads the image pixels itself instead of a stored A matrix. |
| A3 | The accelerator streams W. Each 32-bit word carries 4 int8 weights, or 2 int16 weights with `CTRL.w16`. Each cycle, a pair of weights goes to all 128 lanes. Each lane has two multipliers, so the block does 256 multiply-accumulates per cycle and needs K/2 cycles per weight row. A row takes longer when the bus delivers its weight words more slowly than that. |
| A4 | When a row ends, its 128 int32 sums go to a shadow bank. A drain engine writes them to column m of C while the multipliers start the next row. C is the on-chip result RAM when the result fits there, otherwise DDR3. If statistics are enabled, the block also writes that row's maximum and minimum, and the range unit updates the output range. |
| A5 | Once all M rows are done, the accelerator reports STATUS.done. The CPU then starts the next 128-row tile, back at step A2. |

The three parts of steps A2 to A4, reading, multiplying and writing, run
at the same time inside the block, as described in section 3.

**B. Requantisation.** This is what every "requant" box above means. It
runs right after every GEMM.

| Step | What happens |
|---|---|
| B1 | The CPU reads the output range that the range unit kept (`RNG_VMAX`, `RNG_VMIN`). It computes one output scale for the whole tensor and a few scalars. |
| B2 | The accelerator reads the int32 result, transposed, into its tile RAM, from the result RAM or from DDR3. It derives each row's multiplier, shift and bias from the table it loaded with the GEMM (`CTRL.dpar`). |
| B3 | The accelerator streams out the scaled, rounded and saturated int16 result, with two values packed per 32-bit word. Optional steps follow in the same pipeline: a residual add, a ReLU, a lookup table, and per-row statistics and sums of the output. |


---

## 4. The write-back bug, cycle by cycle

This was the most expensive bug to find in the project. It is drawn at the
level where the mistake becomes visible. Two writes happen back to back, to
addresses that collide in the cache: they map to the same cache line, but
they are different addresses. The first write misses the cache, is fetched
from DDR3, and lands in the cache's RAM. The very next cycle, the second
write misses the same line. To make room, the cache must evict the first
line, which means writing it back to DDR3.

![Cycle diagram of the cache write-back bug. In cycle N the first write lands in the data RAM. In cycle N+1 the second write to the same line misses and the cache issues the write-back using data_rdata_raw, which is the RAM's output from before the cycle-N write landed. The forwarded signal data_rdata already had the correct value and was the fix.](../img/writeback_bug.svg)

What happens, cycle by cycle:

1. **Cycle N: write A lands.** A write updates the cache's data RAM. From
   this cycle on, the RAM holds A's new value.
2. **Cycle N+1: write B misses the same line.** B's address maps to the
   same cache slot as A, but is a different address. This is a miss. The
   line must be evicted to make room. Since the line was just written, it
   is dirty, so its contents must go back to DDR3 first.
3. **The eviction reads the wrong copy.** The write-back logic reads the
   line from a signal called `data_rdata_raw`. This signal is the RAM's
   output from before cycle N's write became visible, one cycle too early.
   It sends A's old value to DDR3 instead of A's new value.
4. **A's data is lost.** DDR3 now holds A's old value where it should hold
   A's new value. Nothing else will rewrite it. The loss is silent and
   permanent.
5. **The fix.** A second signal, `data_rdata`, already existed. It is the
   same read, but forwarded so it reflects a same-cycle write. Using this
   signal for the write-back closes the gap.

*Every lost word on the board was a tile's final write. That write is
always followed immediately by the next tile's first access, which misses
the same cache line. This is exactly the two-cycle pattern above.*

This is why the bug was hard to find:

- The accelerator's own counters showed that every write was issued and
  acknowledged, and this was true. The cache acknowledges a write as soon as
  it lands in the cache, before the write-back happens. The acknowledgement
  was correct. The write-back was wrong.
- The bug needs two misses to the same line on consecutive cycles. A
  testbench driver that waits for each response before sending the next
  request cannot produce this pattern. The bug only appeared once the
  driver was rewritten to send its next request the moment the previous one
  was accepted, the way the accelerator actually behaves.
- Reading the word back after the cache had evicted it showed that the loss
  was permanent. This ruled out a briefly stale read, and pointed to the
  write-back path instead.

---

## 5. How a stalled bus was diagnosed without halting the CPU

This section is not a timing diagram. It shows data flow, because the
mechanism is the point. When the CPU is stuck on a bus access it can never
finish, the debugger cannot halt it. The usual method, reading the program
counter, does not work. A hardware register that watches the bus solved
this.

![Data flow of the watchdog diagnosis: the CPU is wedged and cannot be halted, but the debug module reads memory over the bus directly; the watchdog register on the DDR3 port has latched the oldest unanswered request, and reading it over JTAG names the stalled address, opcode and master.](../img/watchdog_probe.svg)

*The CPU's stalled access blocks the CPU, not the bus. The debug module's
own bus port still works. A register that watches the DDR3 port can be read
out. It reports which request never came back: from which master, to which
address, and for how long.*

This diagnostic broke the longest impasse in the project. The register
(`student_tl_watch.sv`, exposed at `DDR_CTRL0 + 0x4/0x8`) reported, in a
single line, an accelerator write, thirty transactions outstanding on the
port, and a saturated stall counter. This was enough to go straight to the
request mux and find bug 1.
