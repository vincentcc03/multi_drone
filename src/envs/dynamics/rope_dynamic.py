import torch
from src.utils.read_yaml import load_config
import math

class CableDynamicsSimBatch:
    def __init__(self):
        cfg = load_config("env_config.yaml")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.envs = int(cfg.get("envs", 1))

        self.n_cables = int(cfg.get("rope_num", 4))
        rl = float(cfg.get("rl", cfg.get("r_l", 0.25)))
        self.dt = float(cfg.get("dt", 0.005))

        # 计算质心位置：rg是m2的挂载点位置
        # 质心计算：r_cm = (m1 * 0 + m2 * rg) / (m1 + m2) = m2 * rg / (m1 + m2)
        m1 = float(cfg.get("m1", 0.45))
        m2 = float(cfg.get("m2", 0.25))
        m_total = m1 + m2
        rg = cfg.get("r_g", [0.0, 0.0, 0.0])
        rg_tensor = torch.tensor(rg, dtype=torch.float32, device=self.device)
        
        # 计算真实质心位置（相对于几何中心）
        self.com = (m2 / m_total * rg_tensor).view(1, 3)  # (1,3)

        # attachment points about GC in body frame
        alpha = 2 * math.pi / self.n_cables
        r_i_gc = []
        dir_init = []
        theta = math.asin(0.25)  # your init tilt

        for i in range(self.n_cables):
            x = rl * math.cos(i * alpha)
            y = rl * math.sin(i * alpha)
            z = 0.0
            r_i_gc.append([x, y, z])

            # init direction in world
            dir_vec = [
                math.sin(theta) * math.cos(i * alpha),
                math.sin(theta) * math.sin(i * alpha),
                math.cos(theta)
            ]
            dir_init.append(dir_vec)

        self.r_i = torch.tensor(r_i_gc, dtype=torch.float32, device=self.device)  # (n,3)
        self.r_i_com = self.r_i - self.com  # (n,3) attachment points relative to COM in body frame

        dir_init = torch.tensor(dir_init, dtype=torch.float32, device=self.device)  # (n,3)

        # state: (B,n,14)
        self.state = torch.zeros(self.envs, self.n_cables, 14, device=self.device, dtype=torch.float32)
        self.state[:, :, 0:3] = dir_init.unsqueeze(0).expand(self.envs, -1, -1)

        # initial tensions
        T0 = float(cfg.get("cable_initial_tensions", 0.0))
        self.state[:, :, 12] = T0

        self.state[:, :, 13] = 0.0  # T_dot

        # Optional: keep T nonnegative for stability (recommended)
        self.enforce_T_nonneg = bool(cfg.get("enforce_T_nonneg", True))

        self._refresh_views()

    def _refresh_views(self):
        self.dir   = self.state[:, :, 0:3]    # (B,n,3)
        self.w     = self.state[:, :, 3:6]
        self.a     = self.state[:, :, 6:9]
        self.j     = self.state[:, :, 9:12]
        self.T     = self.state[:, :, 12]     # (B,n)
        self.T_dot = self.state[:, :, 13]     # (B,n)

    def dynamics(self, state, action):
        d     = state[:, :, 0:3]
        w     = state[:, :, 3:6]
        a     = state[:, :, 6:9]
        j     = state[:, :, 9:12]
        Tdot  = state[:, :, 13]

        s     = action[:, :, 0:3]   # snap
        Tddot = action[:, :, 3]     # tension ddot

        # d_dot = w x d
        d_dot = torch.cross(w, d, dim=2)

        w_dot = a
        a_dot = j
        j_dot = s

        T_dot  = Tdot
        T_ddot = Tddot

        xdot = torch.cat([
            d_dot,
            w_dot,
            a_dot,
            j_dot,
            T_dot.unsqueeze(-1),
            T_ddot.unsqueeze(-1)
        ], dim=2)

        return xdot

    def rk4_step(self, action):
        dt = self.dt
        s = self.state

        k1 = self.dynamics(s, action)
        k2 = self.dynamics(s + 0.5 * dt * k1, action)
        k3 = self.dynamics(s + 0.5 * dt * k2, action)
        k4 = self.dynamics(s + dt * k3, action)

        self.state = s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # normalize direction to keep |d|=1
        d = self.state[:, :, 0:3]
        self.state[:, :, 0:3] = d / (d.norm(dim=2, keepdim=True) + 1e-8)

        # enforce T >= 0 (very helpful to avoid "compressive cable" blow-ups)
        if self.enforce_T_nonneg:
            self.state[:, :, 12] = torch.clamp(self.state[:, :, 12], min=0.0)

        self._refresh_views()
        return self.state

    def compute_force_torque(self, R_bw):
        """
        Input:
          R_bw: (B,3,3) body->world
        Internal:
          f_world_i = T_i * d_i
          F_world   = sum_i f_world_i
          f_body_i  = R_bw^T f_world_i
          M_body    = sum_i r_i_com(body) x f_body_i
        Output:
          wrench: (B,6) = [F_world(3), M_body(3)]
        """
        B = R_bw.shape[0]

        # per-cable force in world
        f_world = self.T.unsqueeze(-1) * self.dir              # (B,n,3)

        # total force in world
        F_world = f_world.sum(dim=1)                           # (B,3)

        # world -> body
        f_body = torch.einsum("bij,bnj->bni", R_bw.transpose(1, 2), f_world)  # (B,n,3)

        # torque in body about COM: sum r x f
        r = self.r_i_com.unsqueeze(0).expand(B, -1, -1)        # (B,n,3)
        M_body = torch.cross(r, f_body, dim=2).sum(dim=1)      # (B,3)

        return torch.cat([F_world, M_body], dim=1)
