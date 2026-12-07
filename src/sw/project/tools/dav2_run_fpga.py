# SPDX-License-Identifier: CC0-1.0
# SPDX-FileCopyrightText: 2026 RVLab Student Project
"""
Run Depth-Anything V2 on the Nexys Video board: one frame, end to end.

Sequence:
  1. start OpenOCD against the FPGA, reset-halt the CPU and load the program
  2. wait for the program to initialise DDR3 and print DAV2_WAITING_FOR_WEIGHTS
  3. push the ~25 MB weight blob into DDR3 at 0x80000000 over JTAG (~1 min)
  4. write the handshake word so the program starts inference (~95 s)
  5. read the int16 depth map and its scale from DDR3, convert it to float32
     and save it as .npy

Usage (from the repository root, after `source .venv/bin/activate`):

    python -u src/sw/project/tools/dav2_run_fpga.py --timeout 300

Options: --blob for a different weight/image file (see dav2_patch_image.py),
--out for the result path, --verify-sampled to spot-check DDR3 against the
file after loading.

Terms: "OpenOCD" is the program that talks to the board's JTAG debug port;
"hostio" is the 1 kB console ring buffer in BRAM that the program prints
into and this script drains; "sysbus"/"system-bus access" is the debug
module reading memory directly, without the CPU's help -- which is why it
still works when the CPU is wedged.

If the run times out, the script does NOT simply give up. It samples the
accelerator's debug registers and the console indices over sysbus (no halt,
no disturbance), reads the DDR3 stalled-transaction watchdog (student_tl_watch,
the register that located the CPU hang), and only then tries to halt the core
by writing the debug module's haltreq bit directly. OpenOCD's own `halt` is
a no-op on this target. A core wedged on a bus access that never completes
cannot halt at all, and the script says so rather than printing empty
registers.

Two traps this script avoids, both learned the hard way:
  - openocd.start() resets the core. Never attach a second OpenOCD to inspect
    a running board -- every reading would be of a freshly restarted program.
  - `with OpenOcd() as ocd:` sends `shutdown` on exit, which kills the
    OpenOCD a live run depends on. Peek with a raw socket instead.
"""
import argparse
import math
import subprocess
import random
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from flow.tools import openocd  # noqa: E402
from flow.tools.openocd import Hostio  # noqa: E402
from flow.tools.riscv_debug_helper import (  # noqa: E402
    reset_halt_rvlab_cpu, DMControl, DMStatus)

BLOB_ADDR = 0x80000000
GO_ADDR = 0x8F000000
GO_MAGIC = 0xD00DFEED
GO_FRAME   = 0xF00DF00D   # host -> device: a new image is at IMAGE_ADDR
GO_DONE    = 0xD0DEC0DE   # device -> host: result printed, ready for the next
GO_CAMERA  = 0xCA3E2A00   # host -> device: run on the HDMI camera, forever
IMAGE_ADDR = 0x81E00000   # where each input image goes; see main.c
GRAPH_ADDR = 0x81D00000   # the graph file (dav2_graph.py), or a zero word
# The result's address is not hard-coded here: the program prints it in its
# "DAV2_RESULT_Q <count> <addr>" line, so main.c owns that number.


def read_hostio(ocd):
    """Drain the program's stdout ring buffer and return it as text.

    OpenOcd.hostio_read() prints straight to our stdout, which is no use when
    we need to match markers, so this returns the characters instead.

    Both indices are read from the device on every poll rather than kept in a
    host-side mirror. A mirror desynchronises whenever the device restarts
    without the host knowing (a debugger reset, say), and the ring cannot then
    recover: the device computes occupancy as (widx - ridx) & (SIZE-1), so a
    read index even one byte ahead of the write index reads as SIZE-1 --
    permanently "full". The device then spins in obuf_putc (hostio.c:23)
    forever and the program looks hung at whatever line it last printed.
    Measured on hardware as widx=18, ridx=19, enqueued=1023, ring empty.
    """
    widx = ocd.readword(Hostio.OBUF_WIDX)
    ridx = ocd.readword(Hostio.OBUF_RIDX)
    navail = (widx - ridx) & (Hostio.OBUF_SIZE - 1)
    if navail == 0:
        ocd.obuf_ridx = ridx          # keep the lab helper's mirror honest
        return ""

    out = []
    pos = ridx
    wordaddr_last = -1
    word = 0
    for _ in range(navail):
        wordaddr = Hostio.OBUF + (pos & ~3)
        if wordaddr != wordaddr_last:
            word = ocd.readword(wordaddr)
            wordaddr_last = wordaddr
        out.append(chr((word >> ((pos & 3) * 8)) & 0xff))
        pos = (pos + 1) & (Hostio.OBUF_SIZE - 1)

    # pos == widx here, so the ring is always left exactly empty and a skew
    # can never accumulate.
    ocd.writeword(Hostio.OBUF_RIDX, pos)
    ocd.obuf_ridx = pos
    return "".join(out)


def start_program(ocd, elf_filename):
    """Load and start the program without an interactive console.

    OpenOcd.run_prog() puts stdin into raw mode, so it needs a terminal and
    fails under redirection. This is the same sequence minus the console.
    """
    reset_halt_rvlab_cpu(ocd)
    ocd.cmd("lpriscv1.tap.0 arp_examine")
    reset_halt_rvlab_cpu(ocd)
    ocd.cmd("tcl_trace off")
    # Must precede any memory access: without sysbus mode the read/write
    # commands fail silently, so hostio_clear() would leave the ring-buffer
    # indices untouched and we would read stale output from a previous run.
    ocd.cmd("riscv set_mem_access sysbus")

    # Absolute path, braced: OpenOCD resolves relative paths against its own
    # working directory, not ours. A path it cannot open makes load_image and
    # verify_image fail without raising, and `resume` then runs whatever was
    # already in BRAM -- which is the reference program baked into the
    # bitstream, not ours. Check the output rather than trust it.
    elf = str(Path(elf_filename).resolve())
    print(f"loading {elf} ...", flush=True)
    out = ocd.cmd(f"load_image {{{elf}}} 0 elf")
    if "error" in out.lower() or "can't" in out.lower():
        raise RuntimeError(f"load_image failed: {out.strip()}")
    out = ocd.cmd(f"verify_image {{{elf}}} 0 elf")
    if "error" in out.lower() or "differ" in out.lower():
        raise RuntimeError(f"verify_image failed: {out.strip()}")
    ocd.cmd("reg pc 0x80")
    ocd.hostio_clear()
    ocd.cmd("resume")
    print("program started", flush=True)


def dm_halt(ocd, timeout=5.0):
    """Halt the core by driving the debug module directly.

    OpenOCD's own `halt` is a no-op on this target: it returns an empty
    string and `targets` keeps reporting running, so every subsequent `reg`
    read fails. The reset-halt path in flow/tools does work, and it works by
    writing DMControl over dmi, so do the same thing with haltreq instead of
    ndmreset -- that stops the core where it is rather than restarting it.
    Afterwards force OpenOCD to re-poll so its cached target state agrees and
    `reg` is accepted.
    """
    ctrl = DMControl(ocd)
    status = DMStatus(ocd)
    ctrl.dmactive = 1
    ctrl.haltreq = 1
    ctrl.write()

    deadline = time.time() + timeout
    st = status.read()
    while not st.allhalted and time.time() < deadline:
        st = status.read()
    halted = bool(st.allhalted)

    ctrl.haltreq = 0
    ctrl.dmactive = 1
    ctrl.write()

    ocd.cmd("lpriscv1.tap.0 arp_poll")
    ocd.cmd("poll")
    return halted, st


def wait_for_marker(ocd, marker, timeout=120.0, buf=""):
    """Poll hostio until `marker` appears in the program's stdout.

    Returns the text accumulated so far. Also gives up if the program exits
    before the marker shows, which otherwise looks identical to a hang.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        chunk = read_hostio(ocd)
        if chunk:
            buf += chunk
            sys.stdout.write(chunk)
            sys.stdout.flush()
            if marker in buf:
                return buf
            continue
        if ocd.readword(Hostio.FLAGS) & 1:
            retval = ocd.readword(Hostio.RETVAL)
            raise RuntimeError(
                f"program exited (return value {retval}) before {marker!r} appeared")
        time.sleep(0.05)
    raise TimeoutError(f"marker {marker!r} not seen within {timeout}s")


def symbol_address(elf_path, name):
    """Address of a program variable, looked up by symbol.

    The host writes only BRAM variables: once the blob has been pushed
    through system bus access, the CPU no longer observes debugger writes to
    DDR3, so a DDR3 word written by the host is never seen.
    """
    out = subprocess.run(
        ["riscv-none-elf-nm", str(elf_path)],
        capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] == name:
            return int(parts[0], 16)
    raise RuntimeError("symbol " + name + " not found in " + str(elf_path))


def go_address(elf_path):
    """Address of the handshake flag dav2_go (BRAM)."""
    return symbol_address(elf_path, "dav2_go")


def ensure_running(ocd):
    """Resume the CPU if an image load left it halted.

    OpenOCD halts the target to perform load_image and does not resume it
    afterwards. A handshake write then lands correctly but the CPU is frozen,
    so it never leaves its wait loop -- silence that looks exactly like a hang
    inside the model.
    """
    state = ocd.cmd("targets")
    if "halted" in state.lower():
        print("target halted by the image load; resuming", flush=True)
        ocd.cmd("resume")
        return True
    return False


def load_blob(ocd, blob_path, chunk_bytes=2 * 1024 * 1024):
    """Write the weight blob into DDR3 via OpenOCD's system bus access.

    This is by far the slowest step of a board run. The blob lands in DDR3
    through system bus access, which costs a USB round-trip per 32-bit word --
    measured at roughly an hour for 25 MB, not the minutes an ELF load into
    BRAM takes. So transfer in chunks and report progress: a silent hour is
    indistinguishable from a hang, which is exactly the mistake to avoid.
    """
    size = Path(blob_path).stat().st_size
    print(f"loading {size/1e6:.2f} MB of weights to 0x{BLOB_ADDR:08x} "
          f"in {chunk_bytes//1024//1024} MB chunks ...", flush=True)
    t0 = time.time()
    done = 0
    while done < size:
        n = min(chunk_bytes, size - done)
        # min_addr/max_length select the slice of the image to write, so the
        # file is opened once per chunk but only that window is transferred.
        ocd.cmd(f"load_image {{{blob_path}}} 0x{BLOB_ADDR:08x} bin "
                f"0x{BLOB_ADDR + done:08x} 0x{n:x}")
        done += n
        el = time.time() - t0
        rate = done / 1e6 / max(el, 1e-9)
        eta = (size - done) / 1e6 / max(rate, 1e-9)
        print(f"  {done/1e6:6.2f}/{size/1e6:.2f} MB  "
              f"{rate:.3f} MB/s  elapsed {el/60:.1f} min  eta {eta/60:.1f} min",
              flush=True)
    dt = time.time() - t0
    print(f"weights loaded in {dt/60:.1f} min ({size/1e6/max(dt,1e-9):.3f} MB/s)",
          flush=True)


def verify_blob(ocd, blob_path):
    """Spot-check the header so a truncated transfer is caught early."""
    raw = Path(blob_path).read_bytes()[:24]
    magic, version, n_tensors = struct.unpack_from("<3I", raw)
    got_magic = ocd.readword(BLOB_ADDR)
    got_version = ocd.readword(BLOB_ADDR + 4)
    got_n = ocd.readword(BLOB_ADDR + 8)
    if (got_magic, got_version, got_n) != (magic, version, n_tensors):
        raise RuntimeError(
            f"blob header mismatch in DDR3: got {got_magic:08x}/{got_version}/{got_n}, "
            f"expected {magic:08x}/{version}/{n_tensors}")
    print(f"blob header verified in DDR3 ({n_tensors} tensors)", flush=True)


def verify_blob_sampled(ocd, blob_path, nsamp=300, seed=1):
    """Compare random words of DDR3 against the file, with the CPU halted.

    Separates the two explanations for intermittent 'tensor not found':
    DDR3 holding the wrong bytes, or DDR3 holding the right bytes that the
    CPU's read path mangles. The debugger reads through the same cache the
    CPU does, so a clean result does not exonerate the cache -- but a dirty
    one convicts the write path.
    """
    data = Path(blob_path).read_bytes()
    nwords = len(data) // 4
    rng = random.Random(seed)
    bad = 0
    for i in range(nsamp):
        w = rng.randrange(nwords)
        want = struct.unpack_from("<I", data, w * 4)[0]
        got = ocd.readword(BLOB_ADDR + w * 4)
        if got != want:
            bad += 1
            if bad <= 8:
                print("  MISMATCH at +0x%08x: got %08x want %08x"
                      % (w * 4, got, want), flush=True)
    print("blob sample check: %d/%d words mismatched" % (bad, nsamp), flush=True)
    return bad


def pad4(data):
    """load_image writes whole 32-bit words: the last 1 to 3 bytes of a file
    whose size is not a multiple of 4 are dropped. Zero bytes fill the word."""
    return data + bytes(-len(data) % 4)


def send_image(ocd, img_bytes, tmpdir):
    """Write one preprocessed image to IMAGE_ADDR.

    95 kB over JTAG at ~0.37 MB/s is a quarter of a second -- against a
    25 MB weight transfer that is the whole point of loading weights once.
    load_image wants a file, so the bytes go through a temp file; the debug
    module's system-bus writes pass through the same DDR3 cache the CPU
    reads from, so no explicit invalidation is needed.
    """
    f = Path(tmpdir) / "frame.dav2img"
    f.write_bytes(pad4(img_bytes))
    ocd.cmd(f"load_image {{{f}}} 0x{IMAGE_ADDR:08x} bin")


def run_frame(ocd, go, img_bytes, tmpdir, timeout, buf):
    """Send an image, trigger inference, return (result_text, remaining_buf).

    The device sets dav2_go = GO_DONE when it is idle and waiting. Only after
    seeing that is it safe to overwrite the image buffer: the previous frame
    is finished with it.
    """
    for _ in range(int(timeout * 10)):
        if ocd.readword(go) == GO_DONE:
            break
        time.sleep(0.1)
    else:
        raise TimeoutError("device never reported GO_DONE")

    t0 = time.time()
    send_image(ocd, img_bytes, tmpdir)
    print(f"  image sent in {time.time() - t0:.2f} s", flush=True)
    ocd.writeword(go, GO_FRAME)
    text = wait_for_marker(ocd, "DAV2_RESULT_END", timeout=timeout, buf=buf)
    # Everything up to and including this result is consumed; anything the
    # device printed after it (the next GO_DONE banner, say) is carried over.
    head, _, tail = text.partition("DAV2_RESULT_END")
    return fetch_result(ocd, head, tmpdir), tail


def fetch_result(ocd, text, tmpdir):
    """Read the depth map the program left in DDR3.

    The program prints "DAV2_RESULT_Q <count> <addr>". At <addr> lie the
    scale as two int32 (m, sh) and then <count> int16 values; the depth is
    q * m * 2^-sh. The board has no FPU, so the conversion to float is done
    here, exactly as dav2_host does it: the product is exact in float64 and
    is rounded once to float32. The result is therefore bit-identical to
    dav2_host's output file. The 32 kB come back over the JTAG system bus
    with dump_image. Sysbus reads go through the same DDR3 cache the CPU
    wrote, so what comes back is what the program computed.
    """
    m = re.search(r"DAV2_RESULT_Q (\d+) (0x[0-9a-fA-F]+)", text)
    if not m:
        print("no depth map announced in program output")
        return None
    count, addr = int(m.group(1)), int(m.group(2), 16)
    nbytes = 8 + 2 * count
    f = Path(tmpdir) / "result.bin"
    t0 = time.time()
    ocd.cmd(f"dump_image {{{f}}} 0x{addr:08x} {nbytes}")
    raw = f.read_bytes()
    print(f"  result read in {time.time() - t0:.2f} s", flush=True)
    if len(raw) < nbytes:
        print(f"warning: expected {nbytes} bytes, got {len(raw)}")
        return None
    sm, ssh = struct.unpack_from("<2i", raw, 0)
    scale = math.ldexp(sm, -ssh)
    q = struct.unpack_from("<%dh" % count, raw, 8)
    return struct.pack("<%df" % count, *[v * scale for v in q])


def probe_stall(ocd):
    """What to read when inference never finishes.

    Sysbus reads work while the core runs and cannot perturb anything, so
    sample the accelerator and console state first; then read the DDR3
    watchdog register, which is the one source that still answers when the
    core is wedged on a bus access and cannot be halted; then try the halt
    anyway and dump registers if it takes.
    """
    # Sysbus reads work while the core runs, so sample the live state
    # first: this needs no halt and therefore cannot perturb anything.
    GEMM = 0x20010000
    names = ("status", "dbg", "dbg2", "dbg3", "dbg4", "cycles")
    offs  = (0x00, 0x2c, 0x30, 0x34, 0x38, 0x28)
    for k in range(4):
        vals = [ocd.readword(GEMM + o) for o in offs]
        w = ocd.readword(Hostio.OBUF_WIDX)
        r = ocd.readword(Hostio.OBUF_RIDX)
        print("  sample%d widx=%d ridx=%d enq=%d | %s" % (
            k, w, r, (w - r) & (Hostio.OBUF_SIZE - 1),
            " ".join("%s=%08x" % (n, v)
                     for n, v in zip(names, vals))), flush=True)
        time.sleep(1.0)

    # Only then try to stop it. A core wedged on a bus access that
    # never completes cannot retire and so cannot accept a halt;
    # "targets" staying at running is itself the diagnosis.
    # The stalled-transaction watchdog in the DDR3 register block.
    # This is the one source that still answers when the core cannot
    # be halted: it records which request went unanswered, from which
    # master, and for how long.
    DDR_CTRL = 0x1F001000
    wa = ocd.readword(DDR_CTRL + 0x4)
    ws = ocd.readword(DDR_CTRL + 0x8)
    opcode = ws & 0x7
    outst  = (ws >> 3) & 0x1F
    src    = (ws >> 8) & 0xFF
    stall  = (ws >> 16) & 0xFFFF
    opname = {0: "PutFullData", 1: "PutPartialData", 4: "Get"}.get(
        opcode, "op%d" % opcode)
    print("  ddr watchdog: addr=%08x %s source=%d outstanding=%d "
          "stalled=%d cycles%s" % (
              wa, opname, src, outst, stall,
              " (SATURATED -- never answered)"
              if stall == 0xFFFF else ""), flush=True)

    halted, st = dm_halt(ocd)
    print("  dm halt: allhalted=%d anyrunning=%d anyunavail=%d "
          "anyhavereset=%d" % (st.allhalted, st.anyrunning,
                               st.anyunavail, st.anyhavereset),
          flush=True)
    print("  targets:", ocd.cmd("targets").strip()[-30:], flush=True)
    if not halted:
        print("  core did not halt via the debug module either",
              flush=True)
    for r in ("pc", "ra", "sp", "a0", "a1", "a2", "a3", "a4", "a5"):
        print("  %-4s %s" % (r, ocd.cmd("reg " + r).strip()), flush=True)
    for csr in ("dpc", "dcsr", "mcause", "mepc", "mtval", "mstatus", "mcycle"):
        try:
            print("  %-8s %s" % (csr, ocd.cmd("reg " + csr).strip()),
                  flush=True)
        except Exception as exc:      # not all CSRs are exposed
            print("  %-8s <%s>" % (csr, exc), flush=True)
    for i in range(6):
        try:
            ocd.cmd("step")
            print("  step%d %s" % (i, ocd.cmd("reg pc").strip()),
                  flush=True)
        except Exception as exc:
            print("  step%d <%s>" % (i, exc), flush=True)


def save_result(raw, out_path):
    """Write the float depth map as a .npy."""
    if raw is None:
        return
    count = len(raw) // 4
    side = int(round(count ** 0.5))
    vals = struct.unpack("<%df" % count, raw[:count * 4])
    # a square map (the depth) as side x side; other outputs (a graph's,
    # for example class scores) as a vector
    shape = "(%d, %d)" % (side, side) if side * side == count and count > 1 else "(%d,)" % count

    # Write the .npy by hand rather than importing numpy.
    #
    # numpy is not in requirements.txt and is not installed in the flow venv,
    # and a frame costs nearly two minutes on the board -- losing one to an
    # ImportError after the run has already succeeded is not acceptable. The
    # v1.0 format is a short ASCII header plus raw little-endian data, so
    # there is nothing here worth a dependency.
    hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': %s, }" % shape
    hdr += " " * (64 - ((10 + len(hdr) + 1) % 64)) + "\n"
    with open(out_path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(hdr)))
        f.write(hdr.encode("ascii"))
        f.write(raw[:count * 4])
    print(f"saved {out_path} ({shape}, "
          f"range {min(vals):.4f}..{max(vals):.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elf", default="build/sw_project/build/sw.elf")
    ap.add_argument("--blob", default="build/dav2/dav2_weights.bin")
    ap.add_argument("--out", default="build/dav2/fpga_depth.npy",
                    help="output .npy; with several images, a numbered suffix is added")
    ap.add_argument("--image", action="append", default=[],
                    help="a picture (jpg/png/...) to run; repeatable, runs in order")
    ap.add_argument("--synth", action="append", default=[],
                    help="a built-in scene name to run; repeatable")
    ap.add_argument("--dav2img", action="append", default=[],
                    help="an already-preprocessed .dav2img file to run; repeatable")
    ap.add_argument("--size", type=int, default=126)
    ap.add_argument("--cfg", default="src/design/openocd/fpga.cfg")
    ap.add_argument("--verify-sampled", action="store_true",
                    help="compare random blob words in DDR3 against the file")
    ap.add_argument("--cpu-only", action="store_true",
                    help="run the whole model on the RISC-V core, without the "
                         "accelerator (the output then matches dav2_host, not "
                         "dav2_host_emu); expect a much longer frame time")
    ap.add_argument("--camera", action="store_true",
                    help="run on the HDMI camera input and show the depth map on "
                         "the HDMI output, until Ctrl-C (student_hdmi.sv)")
    ap.add_argument("--faces", type=int, default=0, metavar="PCT",
                    help="with --camera and a YuNet graph: detect faces with a score "
                         "threshold of PCT percent and show them on the HDMI output")
    ap.add_argument("--graph", help="a graph file from dav2_graph.py: the graph "
                    "interpreter runs the model instead of the fixed engine")
    ap.add_argument("--timeout", type=float, default=3600.0,
                    help="seconds to wait for inference to finish")
    args = ap.parse_args()

    with openocd.start(REPO / args.cfg) as ocd:
        start_program(ocd, Path(args.elf))
        text = wait_for_marker(ocd, "DAV2_WAITING_FOR_WEIGHTS")
        load_blob(ocd, str(Path(args.blob).resolve()))
        verify_blob(ocd, args.blob)
        if args.verify_sampled:
            verify_blob_sampled(ocd, args.blob)
        if args.graph:
            gf = Path(tempfile.mkdtemp()) / "graph.bin"
            gf.write_bytes(pad4(Path(args.graph).read_bytes()))
            ocd.cmd(f"load_image {{{gf}}} 0x{GRAPH_ADDR:08x} bin")
            print(f"graph {args.graph} at 0x{GRAPH_ADDR:08x}", flush=True)
        else:
            ocd.writeword(GRAPH_ADDR, 0)   # no graph of an earlier session
        ensure_running(ocd)
        if args.cpu_only:
            # read by the program before every frame (main.c, dav2_cpu_only)
            cpu = symbol_address(Path(args.elf).resolve(), "dav2_cpu_only")
            ocd.writeword(cpu, 1)
            print(f"CPU only: dav2_cpu_only at 0x{cpu:08x} set", flush=True)
        if args.faces:
            # read by the camera loop (main.c, dav2_cam_faces)
            fa = symbol_address(Path(args.elf).resolve(), "dav2_cam_faces")
            ocd.writeword(fa, args.faces)
            print(f"faces: score threshold {args.faces} %", flush=True)
        go = go_address(Path(args.elf).resolve())
        print(f"handshake flag at 0x{go:08x} (BRAM)", flush=True)
        ocd.writeword(go, GO_MAGIC)
        text = wait_for_marker(ocd, "DAV2_READY", timeout=120, buf=text)
        print("weights accepted; device is serving frames", flush=True)

        if args.camera:
            # the program loops on its own from here; only print its output
            ocd.writeword(go, GO_CAMERA)
            print("camera mode, Ctrl-C to stop", flush=True)
            try:
                while True:
                    text = wait_for_marker(ocd, "CAM_FRAME_END", timeout=args.timeout)
                    text = ""
            except KeyboardInterrupt:
                print("\nstopped", flush=True)
            return

        # Build the list of images to run. With none given, run the demo
        # picture the exporter baked in, so the default invocation still
        # produces the familiar result.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import dav2_image as di
        frames = []
        for f in args.dav2img:
            frames.append((Path(f).stem, Path(f).read_bytes()))
        for f in args.image:
            q, sc = di.from_file(f, args.size)
            frames.append((Path(f).stem, di.pack(q, sc)))
        for n in args.synth:
            q, sc = di.from_synth(n, args.size)
            frames.append((n, di.pack(q, sc)))
        if not frames:
            demo = REPO / "build/dav2/demo.dav2img"
            if not demo.exists():
                raise SystemExit("no image given and build/dav2/demo.dav2img is missing")
            frames.append(("demo", demo.read_bytes()))

        with tempfile.TemporaryDirectory() as tmpdir:
            for k, (name, img) in enumerate(frames):
                print(f"\n=== frame {k}: {name} ===", flush=True)
                try:
                    result, text = run_frame(ocd, go, img, tmpdir, args.timeout, text)
                except TimeoutError:
                    print("\n--- inference did not finish; probing the core ---", flush=True)
                    probe_stall(ocd)
                    raise
                out = Path(args.out)
                if len(frames) > 1:
                    out = out.with_name(f"{out.stem}_{name}{out.suffix}")
                save_result(result, str(out))
                # keep the .dav2img next to the result so the host oracle can
                # be run on exactly the bytes the board saw
                out.with_suffix(".dav2img").write_bytes(img)


if __name__ == "__main__":
    main()
