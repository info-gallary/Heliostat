"""Batched rigid-body model of a planar MuJoCo robot in torch, read from its
model file (standing in for a URDF and a rigid-body library), and the
least-constraint contact layer built on it.

Planar robots: slide joints along x and z at the root, every hinge axis is +-y,
one dof per joint. Then, exactly,

    M(q)   = sum_b m_b Jc_b^T Jc_b + Iyy_b Jw_b^T Jw_b + armature
    bias   = sum_b m_b Jc_b^T (Jc_b-dot v) - sum_b m_b Jc_b^T g

with Jc_b the Jacobian of body b's centre of mass, Jw_b the signed indicator
of the hinges above b, and Jc-dot v computed from anchor velocities. The
rotational velocity-product term has no component in the plane.

ContactLayer projects a predicted v' onto

    { v_free(q, v, a) + R E beta : beta >= 0 }

in the kinetic metric M(q) (Gauss's least constraint with the prediction as
target). v_free integrates the contact-free robot over the control step. R
maps impulses at floor contact candidates and joint limits, applied at chosen
substeps, to the end-of-step velocity, through the step's linearised
contact-free dynamics. E holds the friction-cone edges and one-sided limits.
"""
import mujoco
import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
G = 9.81


def quat_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PlanarRobot:
    dim = 2   # contact forces have x and z components
    skip = 1  # world x of the root is not observed

    def __init__(self, m, device=DEV, rk4=False):
        assert m.nq == m.nv == m.njnt, "one dof per joint"
        # rk4=True integrates free motion with MuJoCo's RK4 (only for models that use it). The default,
        # semi-implicit Euler, is the stage 5b model, kept unchanged for Hopper and HalfCheetah.
        assert not rk4 or m.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
        self.rk4 = rk4
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.dev, self.nv, self.nb = device, m.nv, m.nbody
        self.parent = m.body_parentid.tolist()
        self.body_pos, self.body_rot = f(m.body_pos), f(np.array([quat_mat(q) for q in m.body_quat]))
        self.jnt_body = m.jnt_bodyid.tolist()
        self.jnt_type = m.jnt_type.tolist()
        self.qpos0, self.jnt_axis, self.jnt_pos = f(m.qpos0), f(m.jnt_axis), f(m.jnt_pos)
        self.slide = f([t == mujoco.mjtJoint.mjJNT_SLIDE for t in self.jnt_type])
        self.hinge_sign = f([m.jnt_axis[j, 1] if t == mujoco.mjtJoint.mjJNT_HINGE else 0.0
                             for j, t in enumerate(self.jnt_type)])
        # body_mask[b, j] = 1 if joint j moves body b (its own joints and its ancestors').
        mask = np.zeros((self.nb, self.nv))
        for b in range(1, self.nb):
            a = b
            while a != 0:
                mask[b, [j for j in range(self.nv) if self.jnt_body[j] == a]] = 1
                a = self.parent[a]
        self.body_mask = f(mask)
        self.anchor_mask = self.body_mask[self.jnt_body]  # anchor j is a point on joint j's body
        self.mass, self.ipos = f(m.body_mass[1:]), f(m.body_ipos[1:])
        rot_inertia = np.zeros((self.nv, self.nv))
        for b in range(1, self.nb):
            iyy = (quat_mat(m.body_iquat[b]) @ np.diag(m.body_inertia[b]) @ quat_mat(m.body_iquat[b]).T)[1, 1]
            jw = mask[b] * np.array([m.jnt_axis[j, 1] if t == mujoco.mjtJoint.mjJNT_HINGE else 0.0
                                     for j, t in enumerate(self.jnt_type)])
            rot_inertia += iyy * np.outer(jw, jw)
        self.rot_inertia = f(rot_inertia + np.diag(m.dof_armature))
        self.damping, self.stiffness = f(m.dof_damping), f(m.jnt_stiffness)
        self.spring_ref = f(m.qpos_spring)
        gear = np.zeros((m.nu, self.nv))
        for i in range(m.nu):
            gear[i, m.jnt_dofadr[m.actuator_trnid[i, 0]]] = m.actuator_gear[i, 0]
        self.gear = f(gear)
        self.implicit_damping = m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
        self.gravity = f([0.0, G])
        # Contact candidates: the lowest point of both end spheres of every capsule.
        floor_mu = float(m.geom_friction[0, 0])
        cand = []
        for g in range(1, m.ngeom):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = quat_mat(m.geom_quat[g])[:, 2] * m.geom_size[g, 1]
                for s in (1, -1):
                    cand.append((int(m.geom_bodyid[g]), m.geom_pos[g] + s * axis, m.geom_size[g, 0],
                                 max(floor_mu, m.geom_friction[g, 0])))
        self.cand_body = torch.as_tensor([c[0] for c in cand], device=device)
        self.cand_local = f([c[1] for c in cand])
        self.cand_drop = f([[0.0, 0.0, c[2]] for c in cand])
        self.cand_mu = [float(c[3]) for c in cand]
        self.limits = [(j, float(lo), float(hi)) for j, (lim, (lo, hi)) in enumerate(zip(m.jnt_limited, m.jnt_range)) if lim]
        self.lim_qadr = [j for j, _, _ in self.limits]  # qpos index = dof index for planar robots

    def fk(self, q):
        """Body rotations (B, nb, 3, 3), origins (B, nb, 3), joint anchors (B, nv, 3), joint axes (B, nv, 3)."""
        B = q.shape[0]
        R = [torch.eye(3, device=self.dev).expand(B, 3, 3)]
        p = [torch.zeros(B, 3, device=self.dev)]
        anchors, axes = [None] * self.nv, [None] * self.nv
        for b in range(1, self.nb):
            Rb = R[self.parent[b]] @ self.body_rot[b]
            pb = p[self.parent[b]] + R[self.parent[b]] @ self.body_pos[b]
            for j in range(self.nv):
                if self.jnt_body[j] != b:
                    continue
                a_w, ax = pb + Rb @ self.jnt_pos[j], Rb @ self.jnt_axis[j]
                anchors[j], axes[j] = a_w, ax
                ang = q[:, j] - self.qpos0[j]
                if self.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                    pb = pb + ax * ang[:, None]
                else:
                    rot = self._axis_rot(ax, ang)
                    Rb, pb = rot @ Rb, a_w + (rot @ (pb - a_w)[..., None]).squeeze(-1)
            R.append(Rb)
            p.append(pb)
        return torch.stack(R, 1), torch.stack(p, 1), torch.stack(anchors, 1), torch.stack(axes, 1)

    @staticmethod
    def _axis_rot(k, ang):
        K = torch.zeros(*k.shape[:-1], 3, 3, device=k.device)
        K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
        K = K - K.transpose(-1, -2)
        s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
        return torch.eye(3, device=k.device) + s * K + (1 - c) * (K @ K)

    def jac(self, pts, mask, kin):
        """Planar (x, z) Jacobians (B, P, 2, nv) of world points pts (B, P, 3); mask (P, nv) selects moving joints."""
        _, _, anchors, axes = kin
        d = pts[:, :, None, :] - anchors[:, None, :, :]  # (B, P, nv, 3)
        s = self.hinge_sign
        jx = torch.where(self.slide.bool(), axes[:, None, :, 0], s * d[..., 2])
        jz = torch.where(self.slide.bool(), axes[:, None, :, 2], -s * d[..., 0])
        mask = mask[None] if mask.dim() == 2 else mask  # (P, nv) shared or (B, P, nv) per sample
        return torch.stack([jx, jz], 2) * mask[:, :, None, :]

    def vp_accel(self, pts, mask, kin, v):
        """Velocity-product acceleration J-dot v of attached points: sum_j s_j v_j y x (v_p - v_anchor_j)."""
        _, _, anchors, _ = kin
        vp = (self.jac(pts, mask, kin) @ v[:, None, :, None]).squeeze(-1)  # (B, P, 2)
        va = (self.jac(anchors, self.anchor_mask, kin) @ v[:, None, :, None]).squeeze(-1)  # (B, nv, 2)
        dv = vp[:, :, None, :] - va[:, None, :, :]  # (B, P, nv, 2)
        w = mask[None] * (self.hinge_sign * v)[:, None, :]  # (B, P, nv)
        return torch.stack([(w * dv[..., 1]).sum(-1), -(w * dv[..., 0]).sum(-1)], -1)

    def dynamics(self, q, v):
        """M(q) and the generalised force from gravity, Coriolis and passive elements."""
        kin = self.fk(q)
        R, p, _, _ = kin
        com = p[:, 1:] + (R[:, 1:] @ self.ipos[..., None]).squeeze(-1)
        mask = self.body_mask[1:]
        Jc = self.jac(com, mask, kin)  # (B, nb-1, 2, nv)
        acc = self.vp_accel(com, mask, kin, v) + self.gravity
        M = torch.einsum("b,Bbin,Bbim->Bnm", self.mass, Jc, Jc) + self.rot_inertia
        f = -self.damping * v - self.stiffness * (q - self.spring_ref) - torch.einsum("b,Bbin,Bbi->Bn", self.mass, Jc, acc)
        return M, f, kin

    def accel(self, q, v, u):
        M, f, kin = self.dynamics(q, v)
        return torch.linalg.solve_ex(M, (f + u @ self.gear)[..., None])[0].squeeze(-1), M, kin

    def free_step(self, q, v, u, h):
        if self.rk4:  # MuJoCo's classic RK4 on (q, v), as mj_RungeKutta does it for slide and hinge joints
            a1, M, kin = self.accel(q, v, u)
            v2 = v + 0.5 * h * a1
            a2 = self.accel(q + 0.5 * h * v, v2, u)[0]
            v3 = v + 0.5 * h * a2
            a3 = self.accel(q + 0.5 * h * v2, v3, u)[0]
            v4 = v + h * a3
            a4 = self.accel(q + h * v3, v4, u)[0]
            return q + h / 6 * (v + 2 * v2 + 2 * v3 + v4), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), M, kin
        M, f, kin = self.dynamics(q, v)
        f = f + u @ self.gear
        A = M + h * torch.diag(self.damping) if self.implicit_damping else M
        v1 = v + h * torch.linalg.solve_ex(A, f[..., None])[0].squeeze(-1)
        return q + h * v1, v1, M, kin

    def contact_points(self, kin):
        """World positions (B, C, 3) of the lowest point of every candidate sphere."""
        R, p, _, _ = kin
        Rc, pc = R[:, self.cand_body], p[:, self.cand_body]
        return pc + (Rc @ self.cand_local[..., None]).squeeze(-1) - self.cand_drop


class ContactLayer(torch.nn.Module):
    def __init__(self, env, slots="all", margin=0.03, limit_margin=0.05, fista_iters=150, k_contacts=None,
                 project_q=False, rk4=False, limit_end=False, slot_config=False, normalise=False):
        super().__init__()
        # rk4, limit_end and slot_config were added for Walker2d (RESEARCH_NOTES, stage 5c diagnostics).
        # All off is the stage 5b layer, unchanged for Hopper and HalfCheetah. slot_config evaluates the
        # impulse columns of slot s (contact Jacobians, limits and M) at the free motion's configuration
        # at substep s instead of at the start of the step.
        # slot_config: False (all columns at the start of the step), True (each slot at the free motion's
        # configuration at its substep) or "end" (slot 0 at the start, later slots at the end configuration
        # q', which stays on the constraint surface when joints are held at limits; stage 9).
        # normalise: column-normalised FISTA (same fixed point, far better conditioning; stage 9).
        self.project_q, self.limit_end, self.slot_config, self.normalise = project_q, limit_end, slot_config, normalise
        u = env.unwrapped
        m = u.model
        if m.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:  # floating-base 3D robot (Ant)
            from robot3d import SpatialRobot
            assert not project_q and not rk4, "the 3D model integrates as MuJoCo does; positions are not projected"
            self.robot = rob = SpatialRobot(m, DEV)
        else:
            self.robot = rob = PlanarRobot(m, DEV, rk4=rk4)
        self.frame_skip, self.h = u.frame_skip, float(m.opt.timestep)
        self.slots = list(range(self.frame_skip)) if slots == "all" else list(slots)
        self.margin, self.limit_margin, self.iters = margin, limit_margin, fista_iters
        self.nq_obs, self.nv = m.nq - rob.skip, m.nv
        self.mass_total = float(m.body_subtreemass[1])
        self.tol = 0.0
        nc, nl = len(rob.cand_mu), len(rob.limits)
        self.k = nc if k_contacts is None else min(k_contacts, nc)
        self.mu = torch.as_tensor(rob.cand_mu, device=DEV)
        self.cand_mask = rob.body_mask[rob.cand_body]
        self.lim_dof = torch.as_tensor([j for j, _, _ in rob.limits], device=DEV)
        self.lim_lo = torch.as_tensor([lo for _, lo, _ in rob.limits], device=DEV)
        self.lim_hi = torch.as_tensor([hi for _, _, hi in rob.limits], device=DEV)
        self.lim_col = torch.arange(nl, device=DEV)
        self.lim_q = torch.as_tensor(rob.lim_qadr, device=DEV)
        if rob.dim == 2:
            # Cone edges per contact: rows (x, z), columns (edge+, edge-) = [[mu, -mu], [1, 1]].
            # Limit impulses are one-sided. E = E_ones + E_sign * mu on the x rows.
            E_ones, E_sign = torch.zeros(2 * self.k + nl, 2 * self.k + nl), torch.zeros(2 * self.k + nl, 2 * self.k + nl)
            for i in range(self.k):
                E_ones[2 * i + 1, 2 * i] = E_ones[2 * i + 1, 2 * i + 1] = 1.0
                E_sign[2 * i, 2 * i], E_sign[2 * i, 2 * i + 1] = 1.0, -1.0
            for i in range(nl):
                E_ones[2 * self.k + i, 2 * self.k + i] = 1.0
        else:
            # MuJoCo's pyramidal cone (condim 3): rows (x, y, z), edges (z +- mu x), (z +- mu y).
            E_ones, E_sign = torch.zeros(3 * self.k + nl, 4 * self.k + nl), torch.zeros(3 * self.k + nl, 4 * self.k + nl)
            for i in range(self.k):
                E_ones[3 * i + 2, 4 * i:4 * i + 4] = 1.0
                E_sign[3 * i, 4 * i], E_sign[3 * i, 4 * i + 1] = 1.0, -1.0
                E_sign[3 * i + 1, 4 * i + 2], E_sign[3 * i + 1, 4 * i + 3] = 1.0, -1.0
            for i in range(nl):
                E_ones[3 * self.k + i, 4 * self.k + i] = 1.0
        self.E_ones, self.E_sign = E_ones.to(DEV), E_sign.to(DEV)

    def full_q(self, q_obs):
        return torch.cat([torch.zeros_like(q_obs[..., :self.robot.skip]), q_obs], -1)

    def columns(self, q, kin, kin_next, q_next=None, mu=None):
        """Impulse directions G (B, nv, 2K + L) at q for the K lowest contact candidates and the
        joint limits, zeroed when inactive, and the matching cone edges E (B, 2K + L, 2K + L).
        mu: optional per-sample friction coefficient (B,) replacing the model file's (stage 10)."""
        rob, B = self.robot, q.shape[0]
        pts = rob.contact_points(kin)
        low = torch.minimum(pts[..., 2], rob.contact_points(kin_next)[..., 2])  # (B, C)
        low_k, idx = torch.topk(low, self.k, dim=-1, largest=False)
        pts_k = torch.gather(pts, 1, idx[..., None].expand(-1, -1, 3))
        mask = self.cand_mask[idx] * (low_k < self.margin)[..., None]  # (B, K, nv)
        J = rob.jac(pts_k, mask, kin)  # (B, K, 2, nv)
        Gc = J.reshape(B, -1, self.nv).transpose(1, 2)  # columns x0, z0, x1, z1, ...
        ql = q[:, self.lim_q]
        near_lo, near_hi = ql < self.lim_lo + self.limit_margin, ql > self.lim_hi - self.limit_margin
        if self.limit_end:  # also active if the limit is reached by the end of the step, as for contacts
            qn = q_next[:, self.lim_q]
            near_lo = near_lo | (qn < self.lim_lo + self.limit_margin)
            near_hi = near_hi | (qn > self.lim_hi - self.limit_margin)
        sign = torch.where(near_lo, 1.0, -1.0) * (near_lo | near_hi)
        Gl = torch.zeros(B, self.nv, len(self.lim_dof), device=q.device)
        Gl[:, self.lim_dof, self.lim_col] = sign
        # Cone edges (mu, 1) and (-mu, 1) for every contact; limit impulses one-sided.
        mu_rows = torch.zeros(B, self.E_ones.shape[0], device=q.device)
        d = self.robot.dim
        for r in range(d - 1):  # the tangential rows of every contact
            mu_rows[:, r:d * self.k:d] = self.mu[idx] if mu is None else mu[:, None].expand(-1, self.k)
        return torch.cat([Gc, Gl], -1), self.E_ones + self.E_sign * mu_rows[..., None]

    def propagator(self, M):
        """Linearised contact-free substep on (dq, dv), with M fixed over the step."""
        rob, h, n = self.robot, self.h, self.nv
        D, K = torch.diag(rob.damping), torch.diag(rob.stiffness)
        Ainv = torch.linalg.inv_ex(M + h * D if rob.implicit_damping else M)[0]
        I = torch.eye(n, device=M.device).expand_as(M)
        vv, vq = I - h * Ainv @ D, -h * Ainv @ K
        return torch.cat([torch.cat([I + h * vq, h * vv], -1), torch.cat([vq, vv], -1)], -2)

    def _system(self, obs, act, nxt, mu=None):
        """The layer's NNLS data: A = L^T R E and b = L^T (v_hat' - v_free), with the pieces forward() needs."""
        k, n, rob = self.nq_obs, self.nv, self.robot
        q, v, u = self.full_q(obs[:, :k]), obs[:, k:], act.clamp(-1, 1)
        qs, vs = q, v
        traj = []  # (q, M, kin) of the free motion at the start of every substep
        for s in range(self.frame_skip):
            q_s = qs
            qs, vs, M, kin = rob.free_step(qs, vs, u, self.h)
            traj.append((q_s, M, kin))
        M0, kin0 = traj[0][1:]
        v_free = vs
        q_next = self.full_q(nxt[:, :k])
        kin_next = rob.fk(q_next)
        Phi = self.propagator(M0)
        powers = [torch.eye(2 * n, device=DEV).expand_as(Phi)]
        for _ in range(self.frame_skip):
            powers.append(powers[-1] @ Phi)
        if self.slot_config:
            resp, Es = [], []
            end = (q_next, rob.dynamics(q_next, v)[0], kin_next) if self.slot_config == "end" else None
            for s in self.slots:
                q_s, M_s, kin_s = end if (end is not None and s > 0) else traj[s]
                Gm, E = self.columns(q_s, kin_s, kin_next, q_next, mu)
                start = torch.cat([torch.zeros_like(Gm), torch.linalg.solve_ex(M_s, Gm)[0]], -2)
                resp.append(powers[self.frame_skip - s] @ start)
                Es.append(E)
        else:
            Gm, E = self.columns(q, kin0, kin_next, q_next, mu)
            start = torch.cat([torch.zeros_like(Gm), torch.linalg.solve_ex(M0, Gm)[0]], -2)  # (B, 2n, kc)
            resp = [powers[self.frame_skip - s] @ start for s in self.slots]  # (B, 2n, kc): (dq, dv) per impulse
            Es = [E] * len(resp)
        RE = torch.cat([r[:, n:] @ E for r, E in zip(resp, Es)], -1)
        Lt = torch.linalg.cholesky_ex(M0)[0].transpose(1, 2)
        return Lt @ RE, (Lt @ (nxt[:, k:] - v_free)[..., None]).squeeze(-1), qs, v_free, RE, resp, Es, Lt

    def forward(self, obs, act, nxt, return_resid=False, mu=None):
        """mu: optional per-sample friction coefficient with the leading shape of obs (stage 10); None
        keeps the model file's coefficients, and the output is then unchanged from before."""
        lead = obs.shape[:-1]
        obs, act, nxt = obs.reshape(-1, obs.shape[-1]), act.reshape(-1, act.shape[-1]), nxt.reshape(-1, nxt.shape[-1])
        k, n = self.nq_obs, self.nv
        A, b, qs, v_free, RE, resp, Es, Lt = self._system(obs, act, nxt, None if mu is None else mu.reshape(-1))
        beta = self.nnls(A, b)
        v_proj = v_free + (RE @ beta[..., None]).squeeze(-1)
        resid = (Lt @ (nxt[:, k:] - v_proj)[..., None]).squeeze(-1).norm(dim=-1) / np.sqrt(self.mass_total)
        if self.tol > 0:
            keep = ((resid - self.tol).clamp(min=0) / resid.clamp(min=1e-9))[:, None]
            v_proj = nxt[:, k:] + keep * (v_proj - nxt[:, k:])
        q_out = nxt[:, :k]
        if self.project_q:  # positions from the robot's own physics with the same impulses
            RQ = torch.cat([r[:, :n] @ E for r, E in zip(resp, Es)], -1)
            q_out = (qs + (RQ @ beta[..., None]).squeeze(-1))[:, 1:]
        out = torch.cat([q_out, v_proj], -1).reshape(*lead, -1)
        return (out, resid.reshape(lead)) if return_resid else out

    def nnls(self, A, b):
        """min ||A beta - b||^2 subject to beta >= 0, by FISTA on the Gram matrix."""
        if self.normalise:  # NNLS is invariant to positive column scaling; unit columns condition the Gram matrix
            scale = A.norm(dim=1, keepdim=True).clamp(min=1e-9)
            A = A / scale
        Q = A.transpose(1, 2) @ A
        c = (A.transpose(1, 2) @ b[..., None]).squeeze(-1)
        if self.normalise:
            # Gershgorin bound on the largest eigenvalue: an upper bound, so FISTA cannot diverge. Power
            # iteration (below) can under-estimate it when the top eigenvalues of unit-column Grams cluster.
            lip = Q.abs().sum(-1).max(-1, keepdim=True).values.clamp(min=1e-9)
        else:
            # Largest eigenvalue of Q by power iteration, with a margin (a batched SVD is ~100x slower).
            x = torch.ones_like(c)
            for _ in range(20):
                x = (Q @ x[..., None]).squeeze(-1)
                x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            lip = 1.2 * (Q @ x[..., None]).squeeze(-1).norm(dim=-1, keepdim=True).clamp(min=1e-9)
        beta = torch.zeros_like(c)
        y, t = beta, 1.0
        for _ in range(self.iters):
            nb = (y - ((Q @ y[..., None]).squeeze(-1) - c) / lip).clamp(min=0)
            t1 = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y, beta, t = nb + (t - 1) / t1 * (nb - beta), nb, t1
        return beta / scale.squeeze(1) if self.normalise else beta


class Graphed:
    """Replays a layer as one CUDA graph per input shape, which removes the
    launch overhead of its many small kernels. Inference only."""

    def __init__(self, layer):
        self.layer, self.graphs = layer, {}

    @torch.no_grad()
    def __call__(self, *args):
        key = tuple(a.shape for a in args)
        if key not in self.graphs:
            static = [a.clone() for a in args]
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.layer(*static)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self.layer(*static)
            self.graphs[key] = (graph, static, out)
        graph, static, out = self.graphs[key]
        for s, a in zip(static, args):
            s.copy_(a)
        graph.replay()
        return out.clone()
