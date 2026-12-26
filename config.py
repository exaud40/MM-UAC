# -*- coding: utf-8 -*-
"""
Created on Sat Dec 26 12:52:24 2026

@author: Exaud
"""

from __future__ import annotations
from dataclasses import dataclass, replace
SKIP = 3  # compression level index meaning


@dataclass(frozen=True)
class Config:
    #network 
    bandwidth_hz: float = 20e6      #total bandwidth W
    speed_max_kmh: float = 300.0    #maximum train speed
    h_ref_db: float = -55.0         #reference channel gain at d_ref
    n0_dbm_hz: float = -100.0       #noise power spectral density
    f_loc_hz: float = 0.8e9         #onboard processing capability
    f_mec_hz: float = 5e9           #MEC processing capability in 2-7 GHz range, default 5 GHz
    # learning 
    buffer_size: int = 10000        #replay buffer
    batch: int = 64                 
    lr_actor: float = 1e-3          
    lr_critic: float = 1e-3         
    discount: float = 0.99          # default discount
    tau: float = 5e-3               # soft-update rate of DDPG-type learners
    hidden: int = 64                # hidden units of every network
    noise_start: float = 0.3        # Gaussian exploration noise
    noise_end: float = 0.05         
    
    #cost 
    alpha: float = 1.0              # delay weight
    beta: float = 0.2               # energy weight
    lam: float = 0.5                # migration-cost weight lambda
    eps: float = 0.5                # weight epsilon between migration delay and migration energy
    t_max_s: float = 30.0           # maximum tolerable delay T^max
    viol_pen: float = 1.0           # penalty varpi per second of delay above T^max
    eta: float = 20.0               # accuracy weight, set per scenario by protocol.eta_rule
    cost_scale: float = 10.0        # reward = -cost / cost_scale 
    reward_signal: str = "proxy"    # 'proxy': mean detection confidence--->practical. 'true': per-frame F1--->upper bound
    
    
    # scenario
    n_users: int = 4                # number of trains N
    isd_m: float = 1500.0           # inter-site distance
    ep_len_s: float = 200.0         # episode length 
    interval_s: float = 10.0        # task arrival interval of each train
    speed_period_s: float = 200.0   # the speed profile rises 0 -> v_max -> 0 with this period
    d_ref_m: float = 250.0          # path-loss reference distance (exponent 2)
    d_min_m: float = 50.0           # minimum link distance
    c_cycles: tuple = (5e9, 20e9)   # range of the required computation C_n (cycles)
    d_bits: tuple = (5e6, 20e6)     # range used only to normalise the task-size feature of the state
    result_ratio: float = 0.5       # result size relative to the received data (nu)
    p_user_w: float = 0.5           # train transmit power
    p_bs_w: float = 2.0             # BS transmit power
    p_mec_w: float = 2.0            # MEC computation power
    kappa: float = 1e-27            # chip coefficient of the onboard energy model
    r_bh_bps: float = 100e6         # backhaul rate between adjacent MEC servers
    
    # multimodal payload and detector 
    n_mod: int = 3                  # camera, LiDAR, radar
    enc_base_s: float = 0.02        # encoding delay e_k(l) = enc_base_s + enc_per_level_s * l
    enc_per_level_s: float = 0.02   
    wait_budget_s: float = 12.0     # synchronous-fusion wait budget tau^w
    scene_len: int = 20             # tasks before the scene group changes
    varsigma0: float = 0.3          # share of the detector load that does not depend on the received data
    bw_mode: str = "optimal"        # 'optimal': convex min-max allocation (P2); 'equal': equal split among the transmitted sensors

    def with_overrides(self, **kw) -> "Config":
        return replace(self, **kw)


TABLE = "dataset/table/accuracy_table.npz"   
META = "dataset/cache_ladder/meta.csv"       
RESULTS, FIGURES = "results", "figures"

RUN = {
    "bandwidth": dict(table=TABLE, meta=META, out=f"{RESULTS}/bandwidth",
                      ws="5,10,20,40", ns="1,2,4,8", levels="0,1,2", only="W,N", varrho=1.0, tmax=30.0, viol_pen=20.0,
                      eval_episodes=40, ep_len=200.0, quick=False),
    "sweeps": dict(table=TABLE, meta=META, out=f"{RESULTS}/sweeps",
                   only="lam,interval,fmec,time", lams="0,0.25,0.5,0.75,1", intervals="2,5,10,20,30", fmecs="2,3,5,7",
                   varrho=1.0, tmax=30.0, viol_pen=20.0, seeds=3, episodes=60, eval_episodes=40, ep_len=200.0, quick=False),
    "online_learning": dict(table=TABLE, meta=META, out=f"{RESULTS}/online_learning",
                            varrho="1,4", tmax="1,2,30", viol_pen=20.0, signal="proxy", bw="equal", seeds=5, episodes=60,
                            eval_episodes=40, seed_offset=41000, ep_len=200.0, margin=0.05, quick=False),
    "plot_bandwidth": dict(csv=f"{RESULTS}/bandwidth/bandwidth.csv", out=FIGURES, dpi=300),
    "plot_sweeps": dict(sweeps=f"{RESULTS}/sweeps/sweeps.csv", time=f"{RESULTS}/sweeps/time_curves.csv", out=FIGURES, dpi=300),
    "plot_online_learning": dict(csv=f"{RESULTS}/online_learning/online_learning.csv", out=FIGURES, margin=None),
}


def parser(name, doc=None):
    import argparse
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key, val in RUN[name].items():
        flag = "--" + key.replace("_", "-")
        if isinstance(val, bool):
            ap.add_argument(flag, action="store_true")
        else:
            ap.add_argument(flag, type=(float if val is None else type(val)), default=val)
    return ap
