import torch
from src.utils.read_yaml import load_config
from src.utils.computer import Omega  # Omega(w_body): (B,4,4), q order must match!

class PayloadDynamicsSimBatch:
    """
    Align with CasADi payload_dyn:
      state: [p(3), v(3), q(4), w(3)]
        p,v: world {I}
        q  : quaternion for body->world
        w  : body {B}
      control wrench:
        F : world {I}
        M : body  {B}
    """
    def __init__(self):
        cfg = load_config("env_config.yaml")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.envs = int(cfg.get("envs", 1))

        # masses for COM-offset inertia update
        self.m1 = float(cfg.get("m1", cfg.get("m_l", 3.0)))  # payload main mass
        self.m2 = float(cfg.get("m2", 0.0))                  # added point mass
        self.m  = self.m1 + self.m2

        self.rl  = float(cfg.get("r_l", 0.25))
        
        # base inertia about GC (or COM if no offset). Here assume diag provided or default disk.
        # If cfg provides Jlcom_diag, use it; else disk as you did.
        I_x = 0.25 * self.m1 * self.rl ** 2
        I_y = 0.25 * self.m1 * self.rl ** 2
        I_z = 0.50 * self.m1 * self.rl ** 2
        self.J_lcom = torch.diag(torch.tensor([I_x, I_y, I_z], device=self.device, dtype=torch.float32))

        # default J = J_lcom; can be updated by set_com_offset_r_g()
        self.J_l = self.J_lcom.clone()
        self.J_inv = torch.linalg.inv(self.J_l)

        self.g  = float(cfg.get("g", 9.81))
        self.dt = float(cfg.get("dt", 0.01))
        self.e3 = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=torch.float32)
        self.state = torch.zeros(self.envs, 13, device=self.device, dtype=torch.float32)
        self.state[:, 6] = 1.0  # q = [1,0,0,0] (MUST match Omega & quat_to_rot convention)
        
        # r_g是m2相对于几何中心的位置，就是配置中的r_g
        r_g = cfg.get("r_g", [0.0, 0.0, 0.0])
        self.r_g = torch.as_tensor(r_g, device=self.device, dtype=torch.float32)
        self.set_com_offset_r_g(self.r_g)
    @torch.no_grad()
    def set_com_offset_r_g(self, r_g_body):
        """
        使用平行轴定理修正惯性矩阵：
          J = J_lcom + (m1*m2/(m1+m2)) * (||r_g||^2 I - r_g r_g^T)
        r_g_body: (3,) - 附加质量m2相对于几何中心的位置
        """
        if self.m2 <= 0.0:
            self.J_l = self.J_lcom.clone()
        else:
            r_g = torch.as_tensor(r_g_body, device=self.device, dtype=torch.float32).view(3, 1)  # (3,1)
            r_gT_r_g = (r_g.t() @ r_g).squeeze()  # scalar
            I3 = torch.eye(3, device=self.device, dtype=torch.float32)
            ratio_m = (self.m1 * self.m2) / (self.m1 + self.m2)
            self.J_l = self.J_lcom + ratio_m * (r_gT_r_g * I3 - (r_g @ r_g.t()))
        
        self.J_inv = torch.linalg.inv(self.J_l)

    def dynamics(self, state, wrench):
        """
        state:  (B,13)
        wrench: (B,6) = [F_world(3), M_body(3)]
        """
        B = state.shape[0]
        p = state[:, 0:3]      # {I}
        v = state[:, 3:6]      # {I}
        q = state[:, 6:10]     # body->world
        w = state[:, 10:13]    # {B}

        F = wrench[:, 0:3]  # {I}
        M = wrench[:, 3:6]  # {B}

        # p_dot = v
        p_dot = v

        # v_dot = -g e3 + F/m
        v_dot = (-self.g * self.e3).unsqueeze(0).expand(B, 3) + F / self.m

        # q_dot = 0.5 * Omega(w) * q
        q_dot = 0.5 * torch.bmm(Omega(w), q.unsqueeze(-1)).squeeze(-1)

        # w_dot = J^{-1} ( M - w x (J w) )
        Jw = torch.einsum("ij,bj->bi", self.J_l, w)              # (B,3)
        w_cross_Jw = torch.cross(w, Jw, dim=1)                   # (B,3)
        w_dot = torch.einsum("ij,bj->bi", self.J_inv, (M - w_cross_Jw))

        return torch.cat([p_dot, v_dot, q_dot, w_dot], dim=1)

    def rk4_step(self, wrench):
        s = self.state
        dt = self.dt

        k1 = self.dynamics(s, wrench)
        k2 = self.dynamics(s + 0.5 * dt * k1, wrench)
        k3 = self.dynamics(s + 0.5 * dt * k2, wrench)
        k4 = self.dynamics(s + dt * k3, wrench)

        self.state = s + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # normalize quaternion (avoid drift)
        q = self.state[:, 6:10]
        self.state[:, 6:10] = q / (q.norm(dim=1, keepdim=True) + 1e-8)

        return self.state
