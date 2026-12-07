# Files and their order of use

This document lists the files of the Depth-Anything V2 project. The files
are listed in the order in which they are used. For each file it states the
purpose, the inputs and the outputs. Generated files are marked
**(generated)**. Do not edit generated files by hand. Edit the file that
produces them instead.

All paths are relative to the repository root. The tools in
`src/sw/project/tools/` are called "tools" below.

## Overview

```
 PyTorch checkpoint ──► export_dav2.py ──► dav2_weights_f32.bin ──► dav2_blob_int.py ──► dav2_weights.bin
                              │                                                               │
                              └──► dav2_blob_config.h ──► C engine (main.c, dav2_*.c)          │
                                                                │                             │
 student_gemm.hjson ──► reggen ──► student_gemm.h ──────────────┤                             │
                              └──► reg_top / reg_pkg .sv ──► RTL ──► bitstream (.bit)          │
                                                                │                             │
                                                     sw.elf ◄───┘                             │
                                                        │                                     │
 photo / synth ──► dav2_image.py ──► *.dav2img ──► dav2_run_fpga.py ◄─────────────────────────┘
                                                        │
                                                        ▼
                                              fpga_depth.npy (depth map)
```

The memory layout in DDR3 at run time is:

| Address | Contents | Written by |
|---|---|---|
| `0x8000_0000` | weight blob (`dav2_weights.bin`, 25 MB) | host, over JTAG, once per session |
| `0x81D0_0000` | graph file (`dav2_graph.bin`), or a zero word | host, over JTAG, once per session |
| `0x81E0_0000` | input image (int16 HWC and a float32 scale) | host, over JTAG, each frame |
| `0x81F1_0000` | result (scale as m, sh, then int16 depth) | board, each frame |
| `0x8200_0000` | activation arena (64 MB) | board, during inference |

The addresses are defined in `src/sw/project/main.c`.

## Step 1. Export the model (once, on a PC with PyTorch)

This step needs `torch`, `numpy`, `PIL`, the upstream model code and the
checkpoint. The project's `.venv` does not contain them. Use a separate
Python environment for this step.

| Order | File | Purpose | Output |
|---|---|---|---|
| 1.1 | `tools/dav2_common.py` | Loads the PyTorch model and the checkpoint. Preprocesses an image. Runs the float reference. The upstream code is found through `DAV2_REF_DIR`, the checkpoint through `DAV2_CKPT` or the Hugging Face cache. | (library) |
| 1.2 | `tools/dav2_numpy.py` | NumPy version of the model. It is the blueprint for the C engine. It was used to check the int8 accuracy before the C code was written. | (reference only) |
| 1.3 | `tools/export_dav2.py` | Folds LayerScale and the attention factor into the weights. Interpolates the positional embedding for the input size. Reshapes convolutions into GEMM matrices. Quantises every weight matrix to int8 per output channel. | `build/dav2/dav2_weights_f32.bin`, `build/dav2/dav2_blob_config.h`, `src/sw/project/dav2_blob_config.h`, `build/dav2/ref_depth.npy`, `build/dav2/ref_rgb.npy` |
| 1.4 | `tools/dav2_blob_int.py` | Called by `export_dav2.py`. It converts the version 2 blob into the version 4 blob. It folds the final LayerNorm into the four DPT projections and turns every float parameter into an integer. The board has no FPU. | `build/dav2/dav2_weights.bin` |
| 1.5 | `tools/dav2_graph.py` | Compiles the model into a graph file: the list of operations, the tensors with their memory offsets, and the weight names. It reads the weight dimensions from `dav2_weights.bin` and checks every K. `python3 tools/dav2_graph.py build/dav2/dav2_weights.bin build/dav2/dav2_graph.bin` | `build/dav2/dav2_graph.bin` |
| 1.6 | `tools/dav2_blob_int.py --phi-header` | Writes the table of the normal distribution for GELU. Run it only if the table format changes. | `src/sw/project/dav2_gelu_phi.h` |

The generated files:

- **`dav2_weights_f32.bin`** (generated): the version 2 blob. The weight
  matrices are int8. The small parameters (scales, biases, LayerNorm) are
  float32. Only `dav2_blob_int.py` reads it.
- **`dav2_weights.bin`** (generated): the version 4 blob that the board
  uses. It has a 64-byte header, a directory of named tensor records
  (72 bytes each), and the tensor data, aligned to 64 bytes. All values
  are integers. The engine checks the magic word `DAV2` and the version
  (`DAV2_VERSION` in `dav2.h`).
- **`dav2_blob_config.h`** (generated): the input size (126), the patch grid
  (9) and the token count (82) as C constants. The C engine is compiled
  with these values. The blob and the program must come from the same
  export.
- **`dav2_graph.bin`** (generated): the graph file. Its format is in
  `src/sw/project/dav2_graph.h`. With it, the graph interpreter runs the
  model instead of the fixed sequence in `dav2_engine.c`. The output is
  bit-identical.
- **`ref_depth.npy`, `ref_rgb.npy`** (generated): the PyTorch float result
  and the input picture of the export image. They are the golden
  reference.

### Other models (general front end, TOSA)

A model other than DAv2 needs neither `export_dav2.py` nor the
hand-written front end. The pipeline is

```
PyTorch model --torch-mlir--> TOSA (MLIR text) --dav2_graph_tosa.py--> weights.bin + graph.bin
```

An ONNX model takes the same path through torch-mlir's ONNX importer. A
model older than opset 17 is upgraded first. TOSA from another source can
be given as a text file in the same way. The front end needs the
`torch-mlir` and `onnx` packages (`pip install torch-mlir onnx`; torch-mlir
20261001 works with torch 2.14 and Python 3.14). `yunet_demo.py` also needs
`onnxruntime` and `opencv-python`. These packages are not in the project's
`.venv`. Use a separate environment.

| Order | File | Purpose | Output |
|---|---|---|---|
| 1.6 | `tools/dav2_graph_tosa.py` | `compile_model(model, size, out_dir)` (PyTorch module in), `onnx_to_tosa(path, size)` (ONNX file in; the command line takes a `.onnx` file with `--size S`) or `compile_tosa(text, out_dir)` (TOSA text in). It corrects the offset of torch-mlir's nearest resize, which rounds instead of taking the floor. A model with several outputs gets one output: the outputs flattened and joined in order. Reads TOSA, folds constant operations, raises the decomposed chains (GELU, SiLU, hard-swish, ReLU6, softmax, LayerNorm, mean, attention), folds BatchNorm and per-channel affine operations into the weights, fuses residual adds, ReLU and GELU into the kernels, and tracks each activation's layout with an index map. Stops with the name of any operation it cannot map. | `<out_dir>/model.tosa.mlir`, `<out_dir>/weights.bin`, `<out_dir>/graph.bin` |
| 1.7 | `tools/dav2_graph_test.py` | Test of 1.6 on four small models with fixed random weights: ResNet, MobileNet (with squeeze-and-excite), ViT and U-Net. For each it runs PyTorch, `dav2_host` and `dav2_host_emu`, and checks that both host builds are bit-identical and that the correlation with PyTorch is above 0.999. | `build/graph_test/<model>/` (`weights.bin`, `graph.bin`, `input.dav2img`, `ref.npy`) |
| 1.8 | `tools/yunet_demo.py` | YuNet face detection (OpenCV Zoo, ONNX) through 1.6. Makes the BGR 0 to 255 input (scale 1/32), runs onnxruntime as the reference and the host builds (or reads a board result with `--result`), decodes the faces as OpenCV's `FaceDetectorYN` does, and draws both results side by side. `--size S` sets the input size (default 320; 128 for the camera). | `build/yunet/` or `--out` (`weights.bin`, `graph.bin`, `model.tosa.mlir`, `<image>.dav2img`, `<image>_faces.png`) |

To run such a model on the board:

```
python -u src/sw/project/tools/dav2_run_fpga.py --blob build/graph_test/resnet/weights.bin \
    --graph build/graph_test/resnet/graph.bin --dav2img build/graph_test/resnet/input.dav2img \
    --out build/graph_test/resnet/fpga.npy
```

The graph sets the input size and the number of outputs. An output that is
not a square map is saved as a vector. The input image must fit the image
region (1.06 MB): 3 × S × S × 2 + 4 bytes, so S is at most about 420.

The steps for a new model:

1. Compile it with 1.6 into `weights.bin` and `graph.bin`.
2. Make the input as a `.dav2img`, with the model's own preprocessing.
3. Run `dav2_host` and `dav2_host_emu` with `DAV2_GRAPH=graph.bin`. Both
   outputs must be bit-identical and close to the original model.
4. Run it on the board with the command above. The result must equal the
   emulator's.
5. Decode the raw output on the PC (boxes, classes, ...).

## Step 2. Prepare input images

| Order | File | Purpose | Output |
|---|---|---|---|
| 2.1 | `tools/dav2_image.py` | Converts a picture or a synthetic scene into the engine's input format. It resizes the picture bilinearly to 126 × 126, applies the ImageNet normalisation and quantises it to ±8191. With `--show` it converts a `.dav2img` back to a PNG. | `*.dav2img` |
| 2.2 | `tools/dav2_patch_image.py` | Contains the synthetic scenes (`gradient`, `checker`, `sphere`, `road`, `spheres`, `stairs`, `pillars`). It was used for an older blob format, in which the image was stored inside the blob. | (scenes for `--synth`) |

- **`*.dav2img`** (generated): 126 × 126 × 3 int16 values in HWC order,
  followed by one float32 scale. The real value is `int16 × scale`.
  `build/dav2/demo.dav2img` is the standard test image.

The runner `dav2_run_fpga.py` can also do this step itself with `--image`
or `--synth`.

## Step 3. Register map (after any change to an `.hjson` file)

| Order | File | Purpose | Output |
|---|---|---|---|
| 3.1 | `src/design/reggen/student_gemm.hjson` | Register map of the GEMM accelerator. | input of reggen |
| 3.2 | `flow reggen.generate` (`flow/reggen.py`) | Generates the register files from every `.hjson`. | `build/reggen/generate/rtl/*_reg_top.sv`, `*_reg_pkg.sv`, `build/reggen/generate/include/reggen/*.h`, `build/reggen/generate/html/` |

After this step, rebuild both `libsys` and `sw_project`. A register change
moves the offsets of all registers after it.

The HDMI block (`student_hdmi.sv`) does not use reggen. Its registers are
decoded in the RTL. The addresses are written by hand in `dav2_camera.c`.

## Step 4. Hardware (RTL and bitstream)

### Source files

| File | Purpose |
|---|---|
| `src/rtl/student/student.sv` | Top of the student area. It decodes the fast bus window (`0x2000_0000` DMA, `0x2001_0000` GEMM, `0x2002_0000` HDMI) and connects the blocks to the pins. |
| `src/rtl/student/student_gemm.sv` | The accelerator. It runs int8 GEMM, convolution with the A tile gathered from the image (`CTRL.gather`), depthwise convolution (`CTRL.dw`), the lookup tables (GELU), LayerNorm, the softmax normalisation, the interpolation, the residual add and a vector add (VADD). With `CTRL.pmax`, VADD and the horizontal interpolation (HLERP) take the maximum instead; max pooling uses both. It reads weights from DDR3 and activations from on-chip RAM. The file holds the ports, the registers and the bus side. The units are in the `student_gemm_*.svh` files below. They are not modules. They are text included inside the module, so they share all its signals. |
| `src/rtl/student/student_gemm_core.svh` | Included by `student_gemm.sv`. The A tile RAM, the A load, the MAC array, the drain and the control state machine. |
| `src/rtl/student/student_gemm_gather.svh` | Included by `student_gemm.sv`. The gather walker that builds the A tile for a convolution. |
| `src/rtl/student/student_gemm_requant.svh` | Included by `student_gemm.sv`. The requantisation job. |
| `src/rtl/student/student_gemm_layernorm.svh` | Included by `student_gemm.sv`. The LayerNorm job. |
| `src/rtl/student/student_gemm_range.svh` | Included by `student_gemm.sv`. The range table and the parameter unit. |
| `src/rtl/student/student_gemm_interp.svh` | Included by `student_gemm.sv`. The horizontal interpolation. |
| `src/rtl/student/student_gemm_vadd.svh` | Included by `student_gemm.sv`. The vector add. |
| `src/rtl/student/student_tlul_mux.sv`, `student_tl_rsp_hold.sv`, `student_tl_watch.sv` | TL-UL bus helpers for the student area. |
| `src/rtl/student/student_irq_ctrl.sv` | Interrupt controller. |
| `src/rtl/student/student_hdmi.sv` | HDMI camera input and monitor output. It captures a 126 × 126 picture (every 5th pixel of the 630 × 630 square at column 325, row 45, the centre of a 720p frame) and shows a 126 × 126 byte picture through a colour map next to the camera picture. The output uses the input's pixel clock, so there is no output without an input. |
| `src/rtl/student/student_tmds_rx.sv` | One HDMI input lane. It does the deserialising, the bit alignment and the TMDS decoding. |
| `src/rtl/student/student_tmds_tx.sv` | One HDMI output lane. It does the TMDS encoding and the serialising. |
| `src/rtl/student/student_edid.sv` | EDID memory and I2C slave. It tells the video source that the display accepts 1280 × 720 at 60 Hz. |
| `src/design/xdc/rvlab_fpga_top.xdc` | Pins and clock constraints of the board. |

### Testbenches

Each testbench runs with `flow <name>.sim_rtl_xsim`. All testbenches are
listed in `flow/__init__.py`. For a module testbench this target opens the
XSim GUI. To run it without the GUI, let the target compile, close the GUI,
then run `xsim simk -R` in `build/<name>/sim_rtl_xsim/`.

| File | What it tests |
|---|---|
| `src/tb/student_gemm_tb.sv` | the accelerator jobs against expected results, including the depthwise (`CTRL.dw`) and maximum (`CTRL.pmax`) modes |
| `src/tb/student_gemm_soc_tb.sv`, `student_gemm_ddr_tb.sv`, `student_gemm_ddrpath_tb.sv`, `student_gemm_droprsp_tb.sv` | the accelerator in the SoC and on the DDR3 path |
| `src/tb/student_hdmi_tb.sv` | the HDMI block with a small simulated camera |
| `src/tb/system_tb.sv` | the whole SoC (`systb_project`) |

### Build order

| Order | Command | Output |
|---|---|---|
| 4.1 | `flow rvlab_fpga_top.syn` | `build/rvlab_fpga_top/syn/` (checkpoint and reports) |
| 4.2 | `flow rvlab_fpga_top.pnr` | `build/rvlab_fpga_top/pnr/` (routed checkpoint, timing and DRC reports) |
| 4.3 | `flow rvlab_fpga_top.bitstream` | **`build/rvlab_fpga_top/bitstream/rvlab_fpga_top.bit`** (generated), `rvlab_fpga_top.io_report.txt` |
| 4.4 | `flow rvlab_fpga_top.program` | loads the `.bit` file into the FPGA |

After steps 4.1 to 4.3, check the warnings in these reports:
`syn/rvlab_fpga_top.*.txt`, `pnr/rvlab_fpga_top.*.txt` and
`bitstream/rvlab_fpga_top.io_report.txt`.

## Step 5. Software (the RISC-V program)

### Source files

`flow sw_project.build` compiles every `.c` file in `src/sw/project/`.
`flow libsys.build` builds the system library first.

| File | Purpose |
|---|---|
| `src/sw/project/main.c` | Program entry. It runs the self-tests, starts DDR3, waits for the weights, and then serves frames from the host or from the HDMI camera. It holds the memory map. In camera mode it shows the depth map, or, when `dav2_cam_faces` is set, the faces a YuNet graph finds. |
| `src/sw/project/dav2.h` | Common header: numeric format, blob format, function list. |
| `src/sw/project/dav2_blob_config.h` | (generated in step 1) model size constants. |
| `src/sw/project/dav2_blob.c` | Reads the weight blob in DDR3. It checks the header and finds tensors by name. |
| `src/sw/project/dav2_engine.c` | The forward pass: patch embedding, 12 transformer blocks, and the DPT head. It calls the kernels in `dav2_ops.c`. |
| `src/sw/project/dav2_graph.c`, `dav2_graph.h` | Graph interpreter. It runs the operations of a graph file with the kernels of `dav2_ops.c` and `dav2_ops_ext.c`. Each kernel uses the accelerator if it can and the CPU otherwise. `main.c` uses it when the runner loaded a graph to `0x81D0_0000`. After each frame it prints the cycles per operation type. |
| `src/sw/project/dav2_ops_ext.c` | Kernels for general models, integer only: elementwise functions (sigmoid, SiLU, tanh, hard-sigmoid, hard-swish, ReLU6), grouped and depthwise convolution, slices, concatenation, softmax, constant tensors, multi-head attention, and elementwise add, sub and mul with broadcasting. A depthwise convolution and a row concatenation run on the block; the others on the CPU. |
| `src/sw/project/dav2_ops.c` | The kernels: arena allocator, fixed-point helpers, GEMM, convolution (an input with a channel count that is not a multiple of 4 is padded for the gather job), LayerNorm, GELU, attention, residual add, max pooling and resampling. |
| `src/sw/project/dav2_accel.c`, `dav2_accel.h` | Driver of `student_gemm`. It splits each operation into accelerator jobs. Without the block, or with the CPU-only flag, it falls back to the CPU kernels with the same result. |
| `src/sw/project/dav2_xf.h` | Real numbers as integer pairs (m, sh), because the core has no FPU. |
| `src/sw/project/dav2_gelu_phi.h` | (generated in step 1.5) GELU table. |
| `src/sw/project/dav2_selftest.c` | Small kernel self-test. Its checksum must match the host build. |
| `src/sw/project/dav2_camera.c`, `dav2_camera.h` | Driver of `student_hdmi`. It captures a picture, converts it to the engine's input, and writes the depth map to the monitor. For face detection it converts the picture to YuNet's input (BGR, 0 to 255, padded to the graph's input size), decodes the faces, and draws the boxes and landmarks on the picture. |
| `src/sw/project/dav2_floatprof.c`, `build_flags.txt` | Optional counter of software float calls. It is off by default. `build_flags.txt` switches it on. |
| `src/sw/link.ld` | Linker script. It sets the program start and the stack tops in on-chip RAM. The main stack ends at `0x3EC00`, the interrupt stack at `0x3F000`. The program's `.bss` ends near `0x3CCC0`, so the main stack has about 8 kB; the deepest call path needs about 6 kB. Check `riscv-none-elf-size -A sw.elf` after the program grows. |

### Build order

| Order | Command | Output |
|---|---|---|
| 5.1 | `flow libsys.build` | `build/libsys/` |
| 5.2 | `flow sw_project.build` | **`build/sw_project/build/sw.elf`** (generated), `sw.disasm`, `sw.mem` |

## Step 6. Check on the host (no board needed)

| Order | File | Purpose | Output |
|---|---|---|---|
| 6.1 | `src/sw/project/host/Makefile` | Builds the same C engine for the PC. | `host/dav2_host`, `host/dav2_host_emu`, `host/dav2_selftest` |
| 6.2 | `host/host_main.c`, `host/host_stubs.c` | Main program and stubs for the PC build. | |
| 6.3 | `host/accel_emu.c`, `accel_emu.h` | C model of `student_gemm`. `dav2_host_emu` drives it through the real driver. | |
| 6.4 | `host/selftest_main.c` | Runs the self-test on the PC. Its checksum must equal the board's. | |

Run:

```
./src/sw/project/host/dav2_host     build/dav2/dav2_weights.bin build/dav2/demo.dav2img out.bin
./src/sw/project/host/dav2_host_emu build/dav2/dav2_weights.bin build/dav2/demo.dav2img out_emu.bin
```

The output (126 × 126 float32) of both programs must be identical. The board
output must also be identical to them.

## Step 7. Run on the board

| Order | File | Purpose | Output |
|---|---|---|---|
| 7.1 | `src/design/openocd/fpga.cfg` | OpenOCD configuration for the JTAG link. | |
| 7.2 | `tools/dav2_run_fpga.py` | Starts OpenOCD and loads `sw.elf`. Writes the weights (`--blob`, default `dav2_weights.bin`) to `0x8000_0000` (about 1 min for 25 MB). For each image, it writes the `.dav2img` data to `0x81E0_0000`, starts the frame, and reads the result from `0x81F1_0000`. `--camera` starts the HDMI camera loop. `--faces PCT` with `--camera` and a YuNet graph shows the detected faces (score threshold PCT %). `--graph FILE` loads a graph file. `--cpu-only` switches the accelerator off. Files are padded to whole 32-bit words, because OpenOCD's `load_image` drops a last partial word. | **`build/dav2/fpga_depth.npy`** (generated), one file per image with a suffix when there are several |

Example:

```
python -u src/sw/project/tools/dav2_run_fpga.py --image photo.jpg --synth road
```

- **`fpga_depth.npy`** (generated): the depth map from the board, as a
  126 × 126 float32 array.

The FPGA loses its configuration at every power cycle. Run
`flow rvlab_fpga_top.program` again before the runner after a power cycle.

Face detection on the camera:

```
python -u src/sw/project/tools/dav2_run_fpga.py --blob build/yunet128/weights.bin \
    --graph build/yunet128/graph.bin --camera --faces 60
```

## Step 8. Analysis (optional)

| File | Purpose |
|---|---|
| `tools/dav2_floatprof_map.py` | Maps the float call sites in a runner log to functions and lines, with `addr2line` on `sw.elf`. Use it only with the counter of `build_flags.txt` switched on. |
| `tools/cyclemodel/` (`build.sh`, `frame.c`, `bench.c`, `calib.c`, `emu.py`) | Cycle model of the accelerator. It estimates the frame time of a hardware change before the RTL is written. |

The comparison pictures in `build/dav2/` (`comparison*.png`,
`ref_depth.png`, `host_depth.png`, `fpga_depth.png`) were made by short
scripts that are not in the repository. They show the FPGA result and the
PyTorch result side by side.

## Which files to change for a new model

| Change | Files |
|---|---|
| new weights, same model structure | step 1 only, then rebuild `sw_project` (new `dav2_blob_config.h`) |
| new input size | `export_dav2.py --size`, then `sw_project`. For the camera, also `CAP_N` in `student_hdmi.sv` and a new bitstream. The capture RAM's bus window allows at most 128 × 128. |
| new structure of the fixed DAv2 engine | `export_dav2.py`, `dav2_blob_int.py`, `dav2_engine.c`, and new kernels in `dav2_ops.c` if needed |
| another model (ONNX or PyTorch) | no source change: `dav2_graph_tosa.py`, then the runner with `--blob` and `--graph`. An unsupported operation needs a new graph operation in `dav2_graph.py`, `dav2_graph.h`, `dav2_graph.c` and a kernel in `dav2_ops_ext.c`, plus its mapping in `dav2_graph_tosa.py`. |
| another model on the camera | its preprocessing and its display in `dav2_camera.c`, and the selection in `main.c` (as for the faces) |
| new accelerator operation | `student_gemm.hjson`, `student_gemm.sv` and the matching `student_gemm_*.svh`, `dav2_accel.c` (driver and a self-test), `host/accel_emu.c`, `student_gemm_tb.sv` |
