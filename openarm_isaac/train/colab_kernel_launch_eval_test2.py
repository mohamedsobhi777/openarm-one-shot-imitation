# Run inside the Colab kernel (colab exec -f): evaluates the sorting checkpoints on the new test split as a child
# process and streams its output, so the kernel stays busy until the end.
import os, subprocess, time

t0 = time.time()
p = subprocess.Popen(["bash", "colab_sort_eval_split.sh", "sort_test2", "test2"] + "sort_m0_s0 sort_gp_s0 sort_ptr_s0 sort_m1_s0 sort_dst_s0 sort_aug_s0 sort_m2_s0 sort_m3_s0 sort_m5_s0 sort_m4_s0 sort_m0aug_s0 sort_m1_s1 sort_m1_s2 sort_m4_s1 sort_m4_s2".split(),
                     cwd="/content/openarm_isaac/train", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                     env={**os.environ, "DUMPS": "sort_m4_s0:sort_test:test sort_m4_s0:sort_test2:test2"})
for line in p.stdout:
    print(f"[{(time.time() - t0) / 60:6.1f} min] {line}", end="", flush=True)
p.wait()
print("queue exit", p.returncode, flush=True)
