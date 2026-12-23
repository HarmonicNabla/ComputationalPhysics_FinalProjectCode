"""FFT (chosen module, chosen fine-grid cells, softening kept at 0.01 pc) vs pairwise: same stars, same start,
kick-drift-kick dt = 0.004, no star mergers. Writes divergence_<tag>.csv every 10 steps and position snapshots
pos_<tag>_<step>.npz every 50 steps.

Usage (from this folder, after compiling direct.c):  PYTHONPATH=../simulation python3 compare_fft_pairwise.py simulate 192 prod192 900"""
import numpy as np, ctypes, sys, importlib, time
modname, fine_cells, tag, n_steps = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
sim = importlib.import_module(modname); sim.FFT_THREADS = 6
if fine_cells != sim.FINE_CELLS: sim.FINE_CELLS = fine_cells; sim.CLUSTER_SOFTENING_PC = 0.01   # only for the finer-cell test
lib = ctypes.CDLL("./direct.so"); P = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
def pairwise(p, m):
    p = np.ascontiguousarray(p); a = np.empty_like(p); lib.pairwise_acc(len(m), P(p), P(m), ctypes.c_double(0.01), P(a)); return a
dt = 0.004
p0, v0, m, _, cid = sim.build_two_cluster_merger(15000, 0.09, 1.5, 3.5, 0.18, 0.9, seed=46)
m = np.ascontiguousarray(m); act = np.ones(len(m), bool)
def fft(p, m): return sim.compute_cluster_gravity(p, m, sim.cluster_centers(p, act, cid), "isolated")[0]
runs = {"fft": [p0.copy(), v0.copy(), fft], "pair": [p0.copy(), v0.copy(), pairwise]}
for r in runs.values(): r.append(r[2](r[0], m))
print("fine cell %.5f pc, softening %.3f pc" % (sim.get_grid("fine").cell_size, sim.CLUSTER_SOFTENING_PC), flush=True)
out = open(f"divergence_{tag}.csv", "w"); out.write("step,time_kyr,mean_dr_pc,median_dr_pc,mean_rel,median_rel,p90_rel,sep_fft_pc,sep_pair_pc\n")
def record(step):
    pf, pp = runs["fft"][0], runs["pair"][0]; dr = np.linalg.norm(pf - pp, axis=1)
    cen = sim.cluster_centers(pp, act, cid); own = np.where(cid[:, None] == 0, cen[0], cen[1]); rel = dr / np.linalg.norm(pp - own, axis=1)
    cf = sim.cluster_centers(pf, act, cid)
    if step % 50 == 0: np.savez_compressed(f"pos_{tag}_{step:04d}.npz", fft=pf, pair=pp, cid=cid)
    out.write("%d,%.3f,%.4e,%.4e,%.4e,%.4e,%.4e,%.5f,%.5f\n" % (step, step * dt * sim.CLUSTER_TIME_MYR * 1e3, dr.mean(), np.median(dr), rel.mean(), np.median(rel), np.percentile(rel, 90), np.linalg.norm(cf[0] - cf[1]), np.linalg.norm(cen[0] - cen[1]))); out.flush()
record(0)
cost = {"fft": 0.0, "pair": 0.0}
for step in range(1, n_steps + 1):
    for k, r in runs.items():
        p, v, f, a = r; v += 0.5 * dt * a; p += dt * v; t0 = time.perf_counter(); a = f(p, m); cost[k] += time.perf_counter() - t0; v += 0.5 * dt * a; r[3] = a
    if step % 10 == 0 or step == 1: record(step)
    if step % 100 == 0: print("step", step, flush=True)
print("seconds per force evaluation: FFT %.3f, pairwise %.3f" % (cost["fft"] / n_steps, cost["pair"] / n_steps)); print("done")
