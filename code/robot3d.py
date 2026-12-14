"""Batched rigid-body model of a floating-base 3D MuJoCo robot in torch, read from its model
file: one free joint at the root body, hinge joints below it (at most one per body). Same
interface as robot_torch.PlanarRobot, so robot_torch.ContactLayer can use it with 3D
friction cones (Ant).

Generalised velocities follow MuJoCo: the free joint's linear velocity is in the world
frame and its angular velocity in the root body's frame. With J_b the world-frame
Jacobians (linear at the centre of mass, angular) of body b,

    M(q)  = sum_b m_b Jl_b^T Jl_b + Ja_b^T I_b Ja_b + armature
    bias  = sum_b m_b Jl_b^T (Jl_b-dot v - g) + Ja_b^T (I_b Ja_b-dot v + w_b x I_b w_b)

where every Jacobian column is a joint axis s (and s x (x - anchor) for points), and its
time derivative uses s-dot = w_owner x s and the anchor velocity. Free motion is
integrated as MuJoCo does it (RK4, or Euler with implicit damping), including its
quaternion update.
"""
import mujoco
import numpy as np
import torch

from robot_torch import DEV, G, quat_mat


def quat_to_mat(q):
    """(..., 4) quaternions (w, x, y, z), normalised here -> (..., 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def axis_angle(s, th):
    """Rotation matrices (..., 3, 3) about unit axes s (..., 3) by angles th (...)."""
    x, y, z = s.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*s.shape[:-1], 3, 3)
    eye = torch.eye(3, device=s.device, dtype=s.dtype).expand_as(K)
    return eye + torch.sin(th)[..., None, None] * K + (1 - torch.cos(th))[..., None, None] * (K @ K)


class SpatialRobot:
    dim = 3   # contact forces have x, y, z components
    skip = 2  # world x and y of the root are not observed

    def __init__(self, m, device=DEV):
        FREE, HINGE = mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE
        assert m.jnt_type[0] == FREE and m.jnt_bodyid[0] == 1 and m.body_parentid[1] == 0
        assert all(t == HINGE for t in m.jnt_type[1:]) and max(m.body_jntnum) <= 1
        assert np.allclose(m.jnt_pos[0], 0)
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        self.dev, self.nq, self.nv, self.nb = device, m.nq, m.nv, m.nbody
        self.rk4 = m.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
        self.implicit_damping = m.opt.integrator == mujoco.mjtIntegrator.mjINT_EULER
        self.parent = m.body_parentid.tolist()
        self.body_pos, self.body_rot = f(m.body_pos), f(np.array([quat_mat(q) for q in m.body_quat]))
        self.body_hinge = [-1] * self.nb
        for j in range(1, m.njnt):
            self.body_hinge[m.jnt_bodyid[j]] = j
        self.jnt_axis, self.jnt_pos = f(m.jnt_axis), f(m.jnt_pos)
        self.jnt_qadr, self.jnt_dadr = m.jnt_qposadr.tolist(), m.jnt_dofadr.tolist()
        self.qpos0 = f(m.qpos0)
        # Owner body of every dof, and body_mask[b, d] = 1 if dof d moves body b.
        self.dof_body = m.dof_bodyid.tolist()
        self.own = torch.as_tensor([b - 1 for b in self.dof_body], device=device)  # owner body (1-based) - 1
        mask = np.zeros((self.nb, self.nv))
        for b in range(1, self.nb):
            a = b
            while a != 0:
                mask[b, [d for d in range(self.nv) if self.dof_body[d] == a]] = 1
                a = self.parent[a]
        self.body_mask = f(mask)
        self.anchor_mask = self.body_mask[self.dof_body]  # anchor d moves with the body that owns dof d
        rot = np.ones(self.nv)
        rot[:3] = 0  # free-joint translations
        self.rot = f(rot)
        self.mass, self.ipos = f(m.body_mass[1:]), f(m.body_ipos[1:])
        self.inertia = f(np.array([quat_mat(m.body_iquat[b]) @ np.diag(m.body_inertia[b]) @ quat_mat(m.body_iquat[b]).T
                                   for b in range(1, self.nb)]))
        self.armature, self.damping = f(m.dof_armature), f(m.dof_damping)
        stiff, self.hinge_q, self.hinge_d = np.zeros(self.nv), [], []
        for j in range(1, m.njnt):
            stiff[self.jnt_dadr[j]] = m.jnt_stiffness[j]
            self.hinge_q.append(self.jnt_qadr[j])
            self.hinge_d.append(self.jnt_dadr[j])
        self.stiffness = f(stiff)
        self.spring_ref = f(m.qpos_spring)
        self.hinge_q, self.hinge_d = torch.as_tensor(self.hinge_q, device=device), torch.as_tensor(self.hinge_d, device=device)
        gear = np.zeros((m.nu, self.nv))
        for i in range(m.nu):
            gear[i, m.jnt_dofadr[m.actuator_trnid[i, 0]]] = m.actuator_gear[i, 0]
        self.gear = f(gear)
        self.gravity = f(m.opt.gravity)
        # Contact candidates: the lowest point of every sphere and of both end spheres of every capsule.
        floor_mu = float(m.geom_friction[0, 0])
        cand = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0:
                continue
            ends = [np.zeros(3)]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = quat_mat(m.geom_quat[g])[:, 2] * m.geom_size[g, 1]
                ends = [axis, -axis]
            elif m.geom_type[g] != mujoco.mjtGeom.mjGEOM_SPHERE:
                continue
            for e in ends:
                cand.append((int(m.geom_bodyid[g]), m.geom_pos[g] + e, m.geom_size[g, 0],
                             max(floor_mu, m.geom_friction[g, 0])))
        self.cand_body = torch.as_tensor([c[0] for c in cand], device=device)
        self.cand_local = f([c[1] for c in cand])
        self.cand_drop = f([[0.0, 0.0, c[2]] for c in cand])
        self.cand_mu = [float(c[3]) for c in cand]
        self.limits = [(self.jnt_dadr[j], float(m.jnt_range[j, 0]), float(m.jnt_range[j, 1]))
                       for j in range(1, m.njnt) if m.jnt_limited[j]]
        self.lim_qadr = [self.jnt_qadr[j] for j in range(1, m.njnt) if m.jnt_limited[j]]

    def fk(self, q):
        """Body rotations (B, nb, 3, 3), origins (B, nb, 3), dof anchors (B, nv, 3), dof axes (B, nv, 3)."""
        B = q.shape[0]
        eye = torch.eye(3, device=self.dev).expand(B, 3, 3)
        R, p = [eye, quat_to_mat(q[:, 3:7])], [torch.zeros(B, 3, device=self.dev), q[:, :3]]
        anchors, axes = [None] * self.nv, [None] * self.nv
        for d in range(3):
            anchors[d], axes[d] = p[1], eye[:, :, d]
            anchors[3 + d], axes[3 + d] = p[1], R[1][:, :, d]
        for b in range(2, self.nb):
            Rp, pp = R[self.parent[b]], p[self.parent[b]]
            Rb, pb = Rp @ self.body_rot[b], pp + (Rp @ self.body_pos[b][:, None]).squeeze(-1)
            j = self.body_hinge[b]
            if j >= 0:
                s = (Rb @ self.jnt_axis[j][:, None]).squeeze(-1)
                c = pb + (Rb @ self.jnt_pos[j][:, None]).squeeze(-1)
                rot = axis_angle(s, q[:, self.jnt_qadr[j]] - self.qpos0[self.jnt_qadr[j]])
                Rb, pb = rot @ Rb, c + (rot @ (pb - c)[..., None]).squeeze(-1)
                anchors[self.jnt_dadr[j]], axes[self.jnt_dadr[j]] = c, s
            R.append(Rb)
            p.append(pb)
        return torch.stack(R, 1), torch.stack(p, 1), torch.stack(anchors, 1), torch.stack(axes, 1)

    def jac_both(self, pts, mask, kin):
        """Linear and angular Jacobians (B, P, 3, nv) of points pts (B, P, 3); mask (P, nv) or (B, P, nv)."""
        _, _, anchors, axes = kin
        r = pts[:, :, None, :] - anchors[:, None]  # (B, P, nv, 3)
        s = axes[:, None].expand_as(r)
        lin = torch.where(self.rot[:, None] > 0, torch.cross(s, r, dim=-1), s)  # (B, P, nv, 3)
        ang = s * self.rot[:, None]
        m = mask[..., None, :]
        return lin.transpose(-1, -2) * m, ang.transpose(-1, -2) * m

    def jac(self, pts, mask, kin):
        return self.jac_both(pts, mask, kin)[0]

    def dynamics(self, q, v):
        """M(q) and the generalised force from gravity, Coriolis and passive elements."""
        kin = self.fk(q)
        R, p, anchors, axes = kin
        Rb = R[:, 1:]
        com = p[:, 1:] + (Rb @ self.ipos[..., None]).squeeze(-1)
        mask = self.body_mask[1:]
        Jl, Ja = self.jac_both(com, mask, kin)  # (B, nb-1, 3, nv)
        Iw = Rb @ self.inertia @ Rb.transpose(-1, -2)
        M = torch.einsum("b,Bbin,Bbim->Bnm", self.mass, Jl, Jl) + torch.einsum("Bbin,Bbij,Bbjm->Bnm", Ja, Iw, Ja)
        M = M + torch.diag(self.armature)
        w = torch.einsum("Bbin,Bn->Bbi", Ja, v)  # body angular velocities
        vc = torch.einsum("Bbin,Bn->Bbi", Jl, v)  # centre-of-mass velocities
        sdot = torch.cross(w[:, self.own], axes, dim=-1) * self.rot[:, None]  # (B, nv, 3)
        Jan, _ = self.jac_both(anchors, self.anchor_mask, kin)  # anchors move with their owner
        van = torch.einsum("Bdin,Bn->Bdi", Jan, v)
        r = com[:, :, None] - anchors[:, None]  # (B, nb-1, nv, 3)
        rd = vc[:, :, None] - van[:, None]
        coef = (mask * self.rot)[None, :, :, None] * v[:, None, :, None]
        acc_l = ((torch.cross(sdot[:, None].expand_as(r), r, dim=-1)
                  + torch.cross(axes[:, None].expand_as(rd), rd, dim=-1)) * coef).sum(2)
        acc_a = (sdot[:, None] * coef).sum(2)
        F = self.mass[:, None] * (acc_l - self.gravity)
        T = (Iw @ acc_a[..., None]).squeeze(-1) + torch.cross(w, (Iw @ w[..., None]).squeeze(-1), dim=-1)
        bias = torch.einsum("Bbin,Bbi->Bn", Jl, F) + torch.einsum("Bbin,Bbi->Bn", Ja, T)
        spring = torch.zeros_like(v).index_copy(1, self.hinge_d, q[:, self.hinge_q] - self.spring_ref[self.hinge_q])
        return M, -self.damping * v - self.stiffness * spring - bias, kin

    def integrate_pos(self, q, v, h):
        """MuJoCo's mj_integratePos for a free root and hinges."""
        wq = v[:, 3:6] * h
        ang = wq.norm(dim=-1, keepdim=True)
        k = torch.where(ang > 1e-9, torch.sin(ang / 2) / ang.clamp(min=1e-9), torch.full_like(ang, 0.5))
        dq = torch.cat([torch.cos(ang / 2), k * wq], -1)
        quat = q[:, 3:7] / q[:, 3:7].norm(dim=-1, keepdim=True).clamp(min=1e-9)
        out = [q[:, :3] + h * v[:, :3], quat_mul(quat, dq)]
        hinge = q[:, 7:] + h * v[:, 6:]
        return torch.cat(out + [hinge], -1)

    def accel(self, q, v, u):
        M, f, kin = self.dynamics(q, v)
        return torch.linalg.solve_ex(M, (f + u @ self.gear)[..., None])[0].squeeze(-1), M, kin

    def free_step(self, q, v, u, h):
        if self.rk4:
            a1, M, kin = self.accel(q, v, u)
            v2 = v + 0.5 * h * a1
            a2 = self.accel(self.integrate_pos(q, v, 0.5 * h), v2, u)[0]
            v3 = v + 0.5 * h * a2
            a3 = self.accel(self.integrate_pos(q, v2, 0.5 * h), v3, u)[0]
            v4 = v + h * a3
            a4 = self.accel(self.integrate_pos(q, v3, h), v4, u)[0]
            return (self.integrate_pos(q, (v + 2 * v2 + 2 * v3 + v4) / 6, h),
                    v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4), M, kin)
        M, f, kin = self.dynamics(q, v)
        f = f + u @ self.gear
        A = M + h * torch.diag(self.damping) if self.implicit_damping else M
        v1 = v + h * torch.linalg.solve_ex(A, f[..., None])[0].squeeze(-1)
        return self.integrate_pos(q, v1, h), v1, M, kin

    def contact_points(self, kin):
        """World positions (B, C, 3) of the lowest point of every candidate sphere."""
        R, p, _, _ = kin
        Rc, pc = R[:, self.cand_body], p[:, self.cand_body]
        return pc + (Rc @ self.cand_local[..., None]).squeeze(-1) - self.cand_drop
