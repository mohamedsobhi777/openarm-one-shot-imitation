# Run inside the Colab kernel (colab exec -f): runs the training queue as a child process and streams its output,
# so the kernel stays busy for the whole queue (a runtime whose kernel is idle is reclaimed after about an hour).
import subprocess, sys, time
jobs, par = "colab_jobs_1.txt", "4"
t0 = time.time()
p = subprocess.Popen(["bash", "colab_queue.sh", jobs, par], cwd="/content/openarm_isaac/train",
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(f"[{(time.time() - t0) / 60:6.1f} min] {line}", end="", flush=True)
p.wait()
print("queue exit", p.returncode, flush=True)
