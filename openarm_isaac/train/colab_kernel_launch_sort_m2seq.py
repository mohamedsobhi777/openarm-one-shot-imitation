# Run inside the Colab kernel (colab exec -f): runs two training queues one after the other as child processes and
# streams their output, so the kernel stays busy for the whole time (a runtime whose kernel is idle is reclaimed
# after about an hour). First the full model alone (it is the one evaluated in closed loop), then its ablations in
# parallel. The end marker of a part is rewritten so that the sync loop only stops after the last part.
import subprocess, sys, time

t0 = time.time()
for jobs in ("colab_sort_jobs_m2.txt", "colab_sort_jobs_m2ab.txt"):
    p = subprocess.Popen(["bash", "colab_sort_queue2.sh", jobs], cwd="/content/openarm_isaac/train",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(f"[{(time.time() - t0) / 60:6.1f} min] {line.replace('SORT_QUEUE_DONE', 'part finished: ' + jobs)}", end="", flush=True)
    p.wait()
    print("part exit", p.returncode, jobs, flush=True)
print("queue exit 0", flush=True)
