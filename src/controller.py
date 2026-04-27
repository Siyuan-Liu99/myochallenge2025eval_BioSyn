from sb3_contrib import RecurrentPPO
import pickle
import numpy as np
from src.planSub import plan_contact_hitter
from src.quat_math import mat2euler, euler2quat, mat2quat, diffQuat, quat2euler


class VecNormAdapter:
    """
    Minimal adapter to replicate VecNormalize observation normalization from a saved .pkl file.
    """
    def __init__(self, pkl_path: str, eps: float = 1e-8, default_clip: float = 10.0):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)

        if isinstance(data, dict):
            obs_rms = data.get("obs_rms", None)
            self.clip = float(data.get("clip_obs", default_clip))
            self.eps = float(data.get("epsilon", eps))
        else:
            obs_rms = getattr(data, "obs_rms", None)
            self.clip = float(getattr(data, "clip_obs", default_clip))
            self.eps = float(getattr(data, "epsilon", eps))

        if obs_rms is None:
            raise ValueError("VecNormAdapter: obs_rms not found in pkl file")

        self.mean = np.asarray(getattr(obs_rms, "mean", None), dtype=np.float32)
        self.var = np.asarray(getattr(obs_rms, "var", None), dtype=np.float32)

        if self.mean is None or self.var is None:
            raise ValueError("VecNormAdapter: obs_rms missing mean/var")

    def normalize_obs(self, obs_vec: np.ndarray) -> np.ndarray:
        x = (obs_vec - self.mean) / np.sqrt(self.var + self.eps)
        return np.clip(x, -self.clip, self.clip).astype(np.float32)


class controller:
    def __init__(self,  model_path, env_norm_path,
                device: str = "cpu"):
        """Load a RecurrentPPO model and optional VecNormalize stats.

        Keeps LSTM state handling compatible with SB3's RecurrentPPO.predict signature.
        """
        self.model = RecurrentPPO.load(model_path, device=device) 
        self.vnorm = VecNormAdapter(env_norm_path) 

        # LSTM internal state placeholder, episode_starts default (internal only)
        self.lstm_states = None
        self.episode_starts = np.ones((1,), dtype=bool)
        # collision handling: if obs[138]==1, return -1 action (internal cache)
        self.collision_detected = False
        self.collision_action = None
        self.collision_time = None
        # expanded observation targets
        self.paddle_pos_target = np.array([1.91  , 0.6677, 1.2373])
        self.paddle_ori_target = np.array([0.6994, -0.1057,  0.6989, -0.1056])
        self.paddle_vel_target = np.array([0.0, 0.0, 0.0])
        self.target_pelvis_pos = np.array([2.0, 0.0])
        self.target_shoulder_pos = np.array([0.1368, 0.14842, 0.70695, -0.7405, -0.343225, 0.805495]) # 反手肩部位置
        self.t_hit = 0.5
        self.delta_x_action = 0.0
        self.time = 0.0   
        self._dt = 0.01 
        self.traj_T_pre   = 0.14  
        self.traj_T_post  = 0.1  
        self.traj_pre_back = 0.15 
        self.traj_pre_lift = 0.00   
        self.traj_post_fwd = 0.1    
        self.traj_post_lift= 0.00  
        
    def reset(self):
        """Reset internal LSTM state and collision cache.

        This mirrors the simple Agent.reset in the example: no external state
        or episode_start management is provided.
        """ 
        self.lstm_states = None
        self.episode_starts = np.ones((1,), dtype=bool)
        self.time = 0.0
        self._traj_ready = False
        self.traj_ready = False
 
        self._t0 = self._thit = self._tend = 0.0
        self._T_pre = self._T_post = 0.0
        self._coeff_pre = self._coeff_post = None
        self._p_prep = self._p_hit = self._p_park = np.zeros(3, dtype=float)
        self._q_prep = self._q_hit = self._q_park = np.array([1.,0.,0.,0.], dtype=float)
        self._v_at_hit = np.zeros(3, dtype=float) 
 
    @staticmethod
    def _minjerk_s(tau):
        # tau in [0,1]
        tau = np.clip(tau, 0.0, 1.0)
        return (10*tau**3 - 15*tau**4 + 6*tau**5)
    @staticmethod

    def _evaluate_quintic(coeff, t, t0, T):
        # coeff: 6, t: scalar
        tau = (t - t0)
        tau = np.clip(tau, 0.0, T)
        a0,a1,a2,a3,a4,a5 = coeff
        p = (((a5*tau + a4)*tau + a3)*tau + a2)*tau*tau + a1*tau + a0
        v = ((5*a5*tau + 4*a4)*tau + 3*a3)*tau*tau + 2*a2*tau + a1
        a = ((20*a5*tau + 12*a4)*tau + 6*a3)*tau + 2*a2
        return p, v, a
     
    @staticmethod
    def _quintic_coeff_1d(p0, v0, a0, p1, v1, a1, T): 
        T2, T3, T4, T5 = T*T, T*T*T, T*T*T*T, T*T*T*T*T
        a0c = p0
        a1c = v0
        a2c = 0.5*a0
        c0 = p1 - (p0 + v0*T + 0.5*a0*T2)
        c1 = v1 - (v0 + a0*T)
        c2 = a1 - a0
        M = np.array([
            [  10.0,  -4.0*T,    0.5*T2],
            [ -15.0,   7.0*T,   -1.0*T2],
            [   6.0,  -3.0*T,    0.5*T2],
        ]) / T3
        a3c, a4c, a5c = M @ np.array([c0, c1, c2], dtype=float)
        return np.array([a0c, a1c, a2c, a3c, a4c, a5c], dtype=float)

    @staticmethod
    def _quintic_coeff_1d(p0, v0, a0, p1, v1, a1, T):
        T = float(T)
        a0c = p0
        a1c = v0
        a2c = 0.5 * a0
        b = np.array([
            p1 - (p0 + v0*T + 0.5*a0*T**2),
            v1 - (v0 + a0*T),
            a1 - a0
        ], dtype=float)
        A = np.array([
            [T**3,     T**4,      T**5],    
            [3*T**2,   4*T**3,    5*T**4],   
            [6*T,     12*T**2,   20*T**3],   
        ], dtype=float)
        a3c, a4c, a5c = np.linalg.solve(A, b)
        return np.array([a0c, a1c, a2c, a3c, a4c, a5c], dtype=float)

    @staticmethod
    def _quat_normalize(qwxyz):
        q = np.asarray(wxyz := qwxyz, float)
        return q / (np.linalg.norm(q) + 1e-12)

    @staticmethod
    def _quat_slerp(q0_wxyz, q1_wxyz, s): 
        q0 = controller._quat_normalize(q0_wxyz)
        q1 = controller._quat_normalize(q1_wxyz)
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        if dot > 0.9995:
            q = q0 + s*(q1 - q0)
            return controller._quat_normalize(q)
        theta = np.arccos(np.clip(dot, -1.0, 1.0))
        sin_th = np.sin(theta)
        q = (np.sin((1.0 - s)*theta)/sin_th)*q0 + (np.sin(s*theta)/sin_th)*q1
        return controller._quat_normalize(q)

    def _build_traj(self, p_hit, q_hit, v_hit, t_hit, t_now):
 
        t_build = float(t_now)
 
        thit_rel = np.round(float(t_hit) / self._dt) * self._dt
        thit_rel = max(thit_rel, self._dt)  
 
        u = np.asarray(v_hit, float)
        if np.linalg.norm(u) < 1e-9:
            u = np.array([1.0, 0.0, 0.0])
        u /= (np.linalg.norm(u) + 1e-12)

        p_hit = np.asarray(p_hit, float)
        q_hit = np.asarray(q_hit, float)

        p_prep = p_hit - self.traj_pre_back * u + np.array([0.0, 0.0, self.traj_pre_lift])
        p_park = p_hit + self.traj_post_fwd * u + np.array([0.0, 0.0, self.traj_post_lift])
        q_prep = q_hit.copy()
        q_park = q_hit.copy()
 
        T_pre_des = min(self.traj_T_pre, max(thit_rel - 0.02, 0.06))
        t0_rel    = thit_rel - T_pre_des
        t0_rel    = np.round(t0_rel / self._dt) * self._dt  
        T_pre     = max(thit_rel - t0_rel, self._dt)     

        T_post    = float(self.traj_T_post)
        tend_rel  = thit_rel + T_post
 
        def coeff3(p0, v0, a0, p1, v1, a1, T):
            c = np.zeros((3, 6), float)
            for k in range(3):
                c[k] = self._quintic_coeff_1d(p0[k], v0[k], a0[k], p1[k], v1[k], a1[k], T)
            return c
        coeff_pre  = coeff3(p_prep, np.zeros(3), np.zeros(3), p_hit,  v_hit,       np.zeros(3), T_pre)
        coeff_post = coeff3(p_hit,  v_hit,       np.zeros(3), p_park, np.zeros(3), np.zeros(3), T_post)
 
        self._traj_ready = True
        self._t0   = t_build + t0_rel
        self._thit = t_build + thit_rel
        self._tend = t_build + tend_rel
        self._T_pre, self._T_post = T_pre, T_post
        self._coeff_pre, self._coeff_post = coeff_pre, coeff_post
        self._p_prep, self._p_hit, self._p_park = p_prep, p_hit, p_park
        self._q_prep, self._q_hit, self._q_park = q_prep, q_hit, q_park
        self._v_at_hit = np.array([
            self._evaluate_quintic(self._coeff_pre[k], self._thit, self._t0, self._T_pre)[1]
            for k in range(3)
        ]) 
        self.traj_ready = True
        self.traj_t0, self.traj_thit, self.traj_tend = self._t0, self._thit, self._tend
        self.T_pre, self.T_post = self._T_pre, self._T_post

    def _sample_traj(self, tnow): 
        if abs(tnow - self._thit) <= 0.5 * self._dt:
            return self._p_hit.copy(), self._v_at_hit.copy(), self._q_hit.copy()
        eps = 1e-9
        if tnow < self._t0 - 1e-6:
            return self._p_prep.copy(), np.zeros(3), self._q_prep.copy()
        if tnow <= self._thit + eps:
            p = np.zeros(3); v = np.zeros(3)
            for k in range(3):
                p[k], v[k], _ = self._evaluate_quintic(self._coeff_pre[k], tnow, self._t0, self._T_pre)
            s = self._minjerk_s((tnow - self._t0) / max(self._T_pre, 1e-9))
            q = self._quat_slerp(self._q_prep, self._q_hit, s)
            return p, v, q
        if tnow <= self._tend + eps:
            p = np.zeros(3); v = np.zeros(3)
            for k in range(3):
                p[k], v[k], _ = self._evaluate_quintic(self._coeff_post[k], tnow, self._thit, self._T_post)
            s = self._minjerk_s((tnow - self._thit) / max(self._T_post, 1e-9))
            q = self._quat_slerp(self._q_hit, self._q_park, s)
            return p, v, q
        return self._p_park.copy(), np.zeros(3), self._q_park.copy()



    def predict(self, observation, deterministic=True):
        """Simplified predict: accepts a single observation (1D array-like),
        applies VecNormalize if available, forwards through the RecurrentPPO
        model while maintaining internal LSTM state, and returns a single
        action array (not batched).

        Behavior matches the example's Agent.get_action: return cached
        -1 action after a detected collision (obs[138]==1).
        """
        obs_arr = np.asarray(observation, dtype=np.float32)
        # episode_starts is an array of shape (1,) - check its first element
        try:
            ep_start_flag = bool(self.episode_starts[0])
        except Exception: 
            ep_start_flag = bool(self.episode_starts)

        if ep_start_flag:
            self.vel = False
            self._traj_ready = False
            self.traj_ready = False

            ball_pos = obs_arr[119:122]
            ball_vel = obs_arr[122:125]
            target_pos, target_quat, v_racket, target_pelvis, n, aux, t_hit, is_forehand = plan_contact_hitter(
                                                                                                    ball_pos, ball_vel
                                                                                                ) 
 
            self.paddle_pos_target = target_pos
            self.paddle_ori_target = target_quat
            self.paddle_vel_target = v_racket
            self.target_pelvis_pos = target_pelvis
            self.t_hit = t_hit 

            p_hit = np.asarray(target_pos, float).copy()
            q_hit = np.asarray(target_quat, float).copy()
            v_hit = np.asarray(v_racket, float).copy()
            self._build_traj(p_hit, q_hit, v_hit, t_hit, t_now = self.time)

        p_t, v_t, q_t = self._sample_traj(self.time)
        self.paddle_pos_target = p_t
        self.paddle_ori_target = q_t 
        if self.time > self.t_hit - 2 * 0.05 and self.time < self.t_hit + 0.05:
            paddle_vel_target = v_t
        else:
            paddle_vel_target = np.array([0.0, 0.0, 0.0])

        paddle_pos = obs_arr[125:128]
        paddle_ori = obs_arr[131:135]
        pelvis_pos = obs_arr[0:3]
        paddle_pos_err = paddle_pos - self.paddle_pos_target
        paddle_ori_err = quat2euler(paddle_ori) - quat2euler(self.paddle_ori_target)
        pelvis_pos_err = pelvis_pos[:2] - self.target_pelvis_pos 
        paddle_vel_err = obs_arr[128:131] - self.paddle_vel_target

        obs_expanded = np.concatenate([
            obs_arr[:144],  
            self.paddle_pos_target, 
            self.paddle_ori_target,
            paddle_pos_err,
            paddle_ori_err,
            paddle_vel_target,
            paddle_vel_err,
            self.target_pelvis_pos,
            pelvis_pos_err,
            obs_arr[144:]  
        ])
 
        obs_norm = self.middle_vnorm.normalize_obs(obs_expanded.reshape(1, -1))
        action, new_state = self.middle_model.predict(
            obs_norm, state=self.lstm_states, episode_start=self.episode_starts, deterministic=deterministic
        )

        self.episode_starts = np.array([False], dtype=bool)
        self.lstm_states = new_state
        
        self.time += 0.01

        return action[0] if np.asarray(action).ndim > 1 else action            
