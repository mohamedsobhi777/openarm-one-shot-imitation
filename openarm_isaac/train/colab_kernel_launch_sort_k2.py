# Run inside the Colab kernel (colab exec -f): runs the training queue on the 3000-pair sorting set as a child process
# and streams its output, so the kernel stays busy for the whole queue (a runtime whose kernel is idle is reclaimed
# after about an hour).
import os, subprocess, time

t0 = time.time()
p = subprocess.Popen(["bash", "colab_sort_queue3.sh", "colab_sort_jobs_k2.txt"], cwd="/content/openarm_isaac/train",
                     env=dict(os.environ, TRAIN="sort_train3k"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(f"[{(time.time() - t0) / 60:6.1f} min] {line}", end="", flush=True)
p.wait()
print("queue exit", p.returncode, flush=True)
