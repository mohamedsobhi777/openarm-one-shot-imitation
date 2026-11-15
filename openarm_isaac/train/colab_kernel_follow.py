# Run inside the Colab kernel (colab exec -f) after the connection of a queue launch was lost. The queue keeps running
# on the VM, but its kernel cell may have ended: the kernel is then idle (an idle runtime is reclaimed after about an
# hour) and the local launch log never receives the end marker that colab_sync.sh waits for before it releases the
# runtime. This cell keeps the kernel busy until no queue script runs, prints progress every 10 minutes, and then
# prints the marker. It prints the marker also when no queue is running at attach time: a follower that attaches
# after the queue has ended (its predecessor's output was lost with another dropped connection) must still report
# the end. Use only for a queue that is known to have started (colab_follow.sh).
import glob, subprocess, time

PATTERN = "colab_sort_queue|colab_queue"
t0 = time.time()


def running():
    return subprocess.run(["pgrep", "-f", PATTERN], capture_output=True).returncode == 0


def progress():
    out = []
    for f in sorted(glob.glob("/content/openarm_isaac/runs/*.log")):
        try:
            lines = [l for l in open(f, errors="ignore") if l.startswith("step")]
        except OSError:
            continue
        if lines:
            out.append(f"{f.split('/')[-1][:-4]} {' '.join(lines[-1].split()[:2])}")
    return "; ".join(out)


seen = running()
print(f"follower attached, queue {'running' if seen else 'not running'}: {progress()}", flush=True)
last = time.time()
while running():
    time.sleep(20)
    if time.time() - last >= 600:
        last = time.time()
        print(f"[{(time.time() - t0) / 60:6.1f} min] {progress()}", flush=True)
print("queue exit (follower)" if seen else "queue exit (follower: no queue running at attach)", flush=True)
