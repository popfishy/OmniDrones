"""Connect the flight and load-sharing loops to the simulated actuators."""

import time
from math import cos

import torch
from torch.nn.functional import normalize


class TransportControl:
    def __init__(self, env, method, response, share, relief=0., attitude_feedback=.75, tracking=0., net_tracking=0., feedforward=0.):
        from omni_drones.controllers.net_indi import CornerAllocator, DualLoopINDI, PredictiveAllocator, lateral_tether_offset
        from omni_drones.utils.torch import quat_rotate

        self.env, self.method, self.share = env, method, share
        self.relief, self.attitude_feedback = relief, attitude_feedback
        self.tracking = tracking
        self.net_tracking = net_tracking
        self.feedforward = feedforward
        self.rotate = quat_rotate
        self.lateral_tether_offset = lateral_tether_offset
        typed = env.formation.new_tensor
        params = env.drone.params['inertia']
        inertia = typed([[params['xx'], params['xy'], params['xz']],
                         [params['xy'], params['yy'], params['yz']],
                         [params['xz'], params['yz'], params['zz']]])
        allocation = torch.block_diag(inertia, typed([[1.]])) @ torch.linalg.inv(env.controller.mixer)
        self.flight = DualLoopINDI(env.formation, env.controller.mass, inertia, allocation, env.controller.max_thrusts,
                                   -typed(env.cfg.sim.gravity), env.control_dt, env.load_acceleration,
                                   env.controller.pos_gain, env.controller.vel_gain, typed([70., 70., 18.]),
                                   typed([16., 16., 7.]), response=response)
        self.predictive = method in ('predictive','separated','damped','sharing','wrench')
        allocator = PredictiveAllocator if self.predictive else CornerAllocator
        self.wrench = method == 'wrench' and getattr(env, 'loaded', False)
        if self.wrench:
            from omni_drones.controllers.net_indi import WrenchAllocator
            allocator = WrenchAllocator
        limit = getattr(env,'allocation_limit',env.group.attachment_max_force * .90)
        self.allocator = allocator(env.formation, env.control_dt, limit)
        if method in ('coordinated','inverse','balanced') and hasattr(env,'transport_reference'):
            self.flight.attitude_gain = typed([320.,320.,35.])
            self.flight.rate_gain = typed([32.,32.,10.])
        self.net_mass = (env.group.n_nodes - 4) * env.group.node_mass + 4 * env.group.corner_mass
        self.rope_mass = env.group.rope_links * env.group.rope_link_mass
        self.span = env.group._rope_geometry()[0]
        self.corner_force = self.allocator.previous.clone()
        self.corner_estimate = self.corner_force.clone()
        self.taut = torch.zeros_like(self.corner_force, dtype=torch.bool)
        self.available_force = torch.zeros_like(self.corner_force)
        self.maximum_error = self.corner_force[:, 0].clone()
        self.residual = self.corner_force[:, 0].clone()
        self.condition = self.residual.clone()
        self.rank = self.residual.clone()
        self.fallback = torch.zeros_like(self.residual, dtype=torch.bool)
        self.observed_mass = self.residual.clone()
        self.load_shift = env.formation.new_zeros((env.num_envs, 3))
        self.latency = []
        self.profile = False
        self.sway_scale = 1.
        self.lateral_trim = 0.
        self.swing_damping = 0.
        self.preview_ticks = 0
        self.load_bank = 0.
        self.terminal_feedback = 0.
        self.terminal_sway = 0.
        self.tip_feedback = 0.
        self.turn_feedforward = 0.
        self.sway_reference = 0.
        self.tether_reference = None
        self.tip_preview = 0.
        self.previous_normal = typed([0., 0., 1.]).expand(len(self.residual), -1).clone()
        self.normal_rate = torch.zeros_like(self.previous_normal)
        self.corner_trim = torch.zeros_like(env.formation)
        self.tip_adjustment = torch.zeros_like(env.formation)
        self.tether_offset = typed(env.group.drone_attachment_offset).expand_as(env.formation)
        self.maximum = env.controller.max_thrusts.sum()
        self.max_tip = float(env.cfg.task.max_attachment_error)
        self.cos_angle_limit = cos(1.05)
        self.rate_limit = 6.
        self.unsafe_attitude = torch.zeros_like(self.fallback)
        self.maximum_rate = self.residual.clone()
        self.minimum_vertical_axis = self.residual.clone().fill_(1.)
        self.observer = None
        mode = getattr(env.cfg.task, 'observer', 'none')
        if mode != 'none':
            from omni_drones.controllers.payload_observer import PayloadObserver
            if method not in ('allocated', 'sharing', 'wrench') or not env.loaded:
                raise ValueError('Payload observers require a loaded, allocated transport loop')
            known = (env.payload_mass, env.half_payload, env.spheres) if mode == 'S1' else None
            self.observer = PayloadObserver(mode, [case['id'] for case in env.payload_scenarios], self.flight,
                                            env.group, env.max_episode_length, env.substeps,
                                            getattr(env.cfg.task, 'sensor_stress', 'none'), known)
            self.last_imu = torch.zeros_like(env.formation)
            self.markers = torch.tensor([0, 5, 30, 35, 14, 15, 20, 21], device=env.device)
            self.endpoint_offset = torch.zeros_like(env.formation)
            self.endpoint_offset[..., 0] = env.group.rope_link_length * .25 + env.group.rope_link_radius
        self.reset = env._reset_idx
        env._reset_idx = self.reset_slots
        if method != 'lee':
            env._apply_control = self.command
        else:
            self.lee_control = env._apply_control
            env._apply_control = self.command_lee
        self.payload = env._apply_payload_forces
        env._apply_payload_forces = self.record
        env.group.collect_coupling_load = True

    def set_tether_reference(self, strength):
        env = self.env
        period = env.control_dt
        steps = torch.arange(env.route_tables.shape[1], device=env.device)
        preview = (steps + self.preview_ticks).clamp_max(len(steps) - 1)
        reference = env.route_tables[:, preview]
        lean = strength * self.lateral_tether_offset(reference[..., 1, :], reference[..., 2, :],
                                                     self.flight.gravity[2], self.span)
        lean[:, steps * period < 8.8] = 0.
        vertical = (self.span**2 - lean.square().sum(-1, keepdim=True)).clamp_min(0.).sqrt() - self.span
        position = torch.cat((lean, vertical), dim=-1)
        velocity = torch.gradient(position, spacing=(period,), dim=(1,))[0]
        acceleration = torch.gradient(velocity, spacing=(period,), dim=(1,))[0]
        self.tether_reference = torch.stack((position, velocity, acceleration), dim=2)

    def reset_slots(self, slots):
        if self.observer is not None:
            if len(slots) != self.env.num_envs:
                raise ValueError('Preloaded transport requires a synchronous reset')
            self.observer.reset()
            self.last_imu.zero_()
            self.flight.nominal.copy_(self.env.load_acceleration)
        self.flight.reset(slots)
        self.allocator.reset(slots)
        for value in (self.corner_force, self.corner_estimate, self.residual, self.fallback, self.observed_mass,
                      self.taut, self.available_force, self.maximum_error, self.condition, self.rank, self.load_shift, self.corner_trim,
                      self.unsafe_attitude, self.maximum_rate, self.tip_adjustment):
            value[slots] = 0
        self.minimum_vertical_axis[slots] = 1.
        self.previous_normal[slots] = self.previous_normal.new_tensor([0., 0., 1.])
        self.normal_rate[slots] = 0.
        return self.reset(slots)

    def record(self):
        env = self.env
        if getattr(env, 'physics_tick', 0):
            self.check_attitude(env.drone.up, env.drone.vel_w[..., 3:])
        if self.method != 'lee':
            thrust = (self.observer.rotor_force(env.motor_commands) if self.observer is not None
                      else env.drone.thrusts[..., 2])
            up = env.drone.up
            if hasattr(self.observer, 'attitude_bias'):
                up = self.rotate(self.observer.attitude_bias, up)
            self.flight.record(up * thrust.sum(-1, keepdim=True), thrust @ self.flight.allocation[:3].T)
        else:
            self.flight.saturated.copy_(((env.motor_commands <= -1.) | (env.motor_commands >= 1.)).any(-1))
        self.payload()

    def check_attitude(self, up, omega):
        vertical_axis = up[..., 2].amin(-1)
        rate = omega.norm(dim=-1).amax(-1)
        self.maximum_rate.copy_(torch.maximum(self.maximum_rate, rate))
        self.minimum_vertical_axis.copy_(torch.minimum(self.minimum_vertical_axis, vertical_axis))
        self.unsafe_attitude |= (vertical_axis < self.cos_angle_limit) | (rate > self.rate_limit)

    def command_lee(self):
        self.lee_control()
        if not self.env.resetting:
            drone = self.env.drone
            self.check_attitude(drone.up, drone.vel_w[..., 3:])

    def sample_markers(self, position, velocity):
        env = self.env
        rope, rotation = env.group.rope_ends_view.get_world_poses(clone=False)
        endpoint = rope + self.rotate(rotation, self.endpoint_offset)
        nodes = env.group.net_nodes_view.get_world_poses(clone=False)[0][:, self.markers]
        markers = torch.cat((position, torch.cat((endpoint, nodes), 1) - env.envs_positions[:, None]), 1)
        acceleration = (velocity - self.last_imu) / env.control_dt
        self.last_imu.copy_(velocity)
        return self.observer.sample(markers, acceleration, env.command_position, env.conditioning)

    def command(self):
        env = self.env
        if env.resetting:
            return
        position, rotation, velocity, omega = env.drone.get_state()[..., :13].split((3, 4, 3, 3), -1)
        velocity = velocity - torch.linalg.cross(omega, self.rotate(rotation, env.carrier_com))
        if self.observer is not None:
            ready = self.sample_markers(position, velocity)
            position, velocity = self.observer.position, self.observer.imu_velocity
            if hasattr(self.observer, 'attitude_bias'):
                rotation, omega = self.observer.attitude(rotation, omega)
            matrix = self.flight.observe(rotation, velocity, omega)
            self.observer.weigh(self.flight, env.conditioning, omega)
            self.observer.compensate(self.flight, env.conditioning)
            corners = self.observer.corners if ready else position
            corner_vel = self.observer.corner_velocity if ready else velocity
        else:
            matrix = self.flight.observe(rotation, velocity, omega)
            ready = hasattr(env.group, 'tip_state')
            corners = env.group.net_nodes_view.get_world_poses(clone=False)[0][:, env.group.corner_indices] - env.envs_positions[:, None]
            corner_vel = env.group.net_nodes_view.get_velocities(clone=False)[:, env.group.corner_indices, :3]
        self.check_attitude(matrix[..., 2], omega)
        carrier = env.cfg.task.carrier
        sway = (carrier.anti_sway_position_gain * (corners - position)
                + carrier.anti_sway_velocity_gain * (corner_vel - velocity)
                + carrier.horizontal_feedforward * env.command_velocity)
        acceleration = env.feedforward.clone()
        desired_position, desired_velocity = env.command_position, env.command_velocity
        if hasattr(env, 'transport_reference'):
            if ready and hasattr(self.observer, 'correct') and not env.conditioning:
                acceleration += self.observer.correct(self, matrix, omega, desired_position, desired_velocity)
            acceleration[..., :2] += self.sway_scale * sway[..., :2]
            if ready and self.swing_damping:
                relative = corner_vel[..., :2] - velocity[..., :2]
                acceleration[..., :2] += self.swing_damping * relative.clamp(-1., 1.)
            if ready and self.terminal_feedback and not env.conditioning:
                target_position, target_velocity, _ = env.transport_reference.unbind(1)
                gate = (1. - target_velocity.norm(dim=-1) / .12).clamp(0., 1.)
                center = self.observer.center if self.observer is not None else env.net_center
                speed = self.observer.velocity if self.observer is not None else env.net_velocity
                horizontal = (1.9 * (target_position - center) - 2.1 * speed)[..., :2].clamp(-1.6, 1.6)
                acceleration[..., :2] += self.terminal_feedback * horizontal[:, None] * gate[:, None, None]
            if self.method == 'coordinated' and hasattr(env, 'planned_force'):
                _, target_velocity, target_acc = env.transport_reference.unbind(1)
                correction = .8*(env.reference-env.net_center)+.35*(target_velocity-env.net_velocity)
                acceleration += correction[:,None].clamp(-1.,1.)
                acceleration[..., :2] -= .72*sway[..., :2]
                acceleration[..., :2] += .16*target_acc[:,None,:2]
                self.load_bank = .45
            if self.method in ('inverse','balanced') and hasattr(env,'planned_force'):
                _, target_velocity, target_acc = env.transport_reference.unbind(1)
                lean = normalize(target_acc+self.flight.gravity,dim=-1)*self.span
                relative = corner_vel-velocity + (env.command_velocity-target_velocity[:,None])
                sway_error = 1.4*(corners-position+lean[:,None])+1.8*relative
                acceleration[..., :2] += sway_error[..., :2]-sway[..., :2]
                if self.method=='balanced':
                    extension = env.group.relative_tip
                    axial = extension.norm(dim=-1)
                    rate = ((corner_vel-env.group.tip_state[...,6:9])*normalize(extension,dim=-1)).sum(-1)
                    target = env.planned_force.norm(dim=-1)/env.group.attachment_stiffness
                    deviation = (axial+.075*rate-target).clamp(-.04,.065)
                    deviation -= deviation.mean(1,keepdim=True)
                    acceleration += (42*deviation[...,None]*normalize(extension,dim=-1)).clamp(-2.,2.)
                    acceleration[...,2] -= 55*(axial+.06*rate-.083).clamp(0.,.05)
            if self.method in ('separated','damped','sharing','wrench'):
                from omni_drones.controllers.net_indi import separation_feedback
                acceleration += separation_feedback(position,velocity)
            if (self.predictive or self.method in ('allocated','coordinated','inverse','balanced')) and ready:
                coupled = getattr(self.observer,'compliance','legacy')!='legacy'
                if not coupled:
                    acceleration += self.distribute(position, rotation, corners, acceleration)
                    desired_position = desired_position + self.corner_trim
                if self.observer is not None and not env.conditioning:
                    payload = env.payload if self.observer.mode == 'S3' else None
                    height = self.observer.trim(self.previous_normal, env.transport_reference, payload)
                    if coupled:
                        desired_position = desired_position.clone()
                    desired_position[..., 2] += height
                    if getattr(env,'pickup',False) and self.observer.variant>=2:
                        desired_velocity = desired_velocity.clone()
                        desired_velocity[...,2] += self.observer.vertical_rate
                        acceleration[...,2] += self.observer.vertical_acc
                if coupled:
                    acceleration += self.distribute(position, rotation, corners, acceleration)
                    desired_position = desired_position + self.corner_trim
            env.motor_commands = self.flight.command(matrix, desired_position - position,
                                                     desired_velocity - velocity, acceleration, env.yaw)
            return
        if self.tether_reference is not None:
            step = (env.progress_buf.long() + 1).clamp_max(env.max_episode_length)
            offset, rate, curvature = (self.tether_reference[env.route, step] * env.released[:, None, None]).unbind(1)
            desired_position = desired_position + offset[:, None]
            desired_velocity = desired_velocity + rate[:, None]
            acceleration += curvature[:, None].clamp(-2., 2.)
            sway += (carrier.anti_sway_position_gain * offset + carrier.anti_sway_velocity_gain * rate)[:, None]
        if self.sway_reference:
            step = (env.progress_buf.long() + 1).clamp_max(env.max_episode_length)
            preview = (step + self.preview_ticks).clamp_max(env.max_episode_length)
            _, velocity_ref, acceleration_ref = env._reference(preview).unbind(1)
            lean = self.lateral_tether_offset(velocity_ref, acceleration_ref, self.flight.gravity[2], self.span)
            lean = lean * env.released[:, None]
            sway[..., :2] += self.sway_reference * carrier.anti_sway_position_gain * lean[:, None]
        scale = self.sway_scale
        if self.terminal_sway:
            now = env.progress_buf * env.control_dt
            remaining = env.route_end[env.route] - now
            gate = ((.5 - remaining) / .8).clamp(0., 1.) * env.released
            scale = (self.sway_scale + self.terminal_sway * gate)[:, None, None]
        acceleration[..., :2] += scale * sway[..., :2]
        if self.swing_damping:
            relative = corner_vel[..., :2] - velocity[..., :2]
            if self.tether_reference is not None:
                relative += rate[:, None, :2]
            acceleration[..., :2] += self.swing_damping * relative.clamp(-1., 1.)
        if self.tracking or self.net_tracking or self.feedforward or self.turn_feedforward:
            shift, shift_rate = self.track_load(acceleration)
            desired_position = desired_position + shift[:, None]
            desired_velocity = desired_velocity + shift_rate[:, None]
        if self.terminal_feedback:
            finish = env.route_end[env.route] - .25
            ramp = ((env.progress_buf * env.control_dt - finish) / .65).clamp(0., 1.) * env.released
            final = env.route_tables[env.route, -1, 0]
            horizontal = (1.9 * (final - env.net_center) - 2.1 * env.net_velocity)[..., :2].clamp(-1.6, 1.6)
            acceleration[..., :2] += self.terminal_feedback * horizontal[:, None] * ramp[:, None, None]
        if hasattr(env.group, 'relative_tip'):
            extension = env.group.relative_tip
            tip = extension.norm(dim=-1)
            if self.tip_preview:
                tip_state = env.group.tip_state
                relative_velocity = tip_state[..., 9:12] - tip_state[..., 6:9]
                rate = (relative_velocity * extension).sum(-1) / tip.clamp_min(1e-5)
                loaded = env.progress_buf * env.control_dt >= 8.8
                tip = tip + loaded[:, None] * self.tip_preview * rate.clamp(0., .3)
            relief = (tip - .086).clamp_min(0.) * self.relief
            acceleration[..., 2] -= relief.clamp_max(3.5) * env.released[:, None]
            if self.lateral_trim:
                correction = self.lateral_trim * extension[..., :2] * ((tip - .075) / .035).clamp(0., 1.)[..., None]
                acceleration[..., :2] += correction.clamp(-1.5, 1.5) * env.released[:, None, None]
        if self.method == 'allocated' and hasattr(env.group, 'tip_state'):
            acceleration.add_(self.distribute(position, rotation, corners, acceleration))
            desired_position = desired_position + self.corner_trim
        env.motor_commands = self.flight.command(matrix, desired_position - position,
                                                 desired_velocity - velocity, acceleration, env.yaw)

    def track_load(self, acceleration):
        env = self.env
        step = (env.progress_buf.long() + 1).clamp_max(env.max_episode_length)
        position, velocity, reference_acc = env._reference(step).unbind(1)
        if self.preview_ticks:
            preview_step = (step + self.preview_ticks).clamp_max(env.max_episode_length)
            reference_acc = env._reference(preview_step)[:, 2]
        error = 4 * (position - env.cube_position) + 1.8 * (velocity - env.cube_velocity)
        gate = ((env.progress_buf * env.control_dt - 8.8) / .65).clamp(0., 1.) * env.released
        acceleration[..., :2] += self.tracking * error[:, None, :2].clamp(-2.8, 2.8) * gate[:, None, None]
        sway = .83 * (env.net_velocity[..., :2] - velocity[..., :2]) + .75 * (env.net_center[..., :2] - position[..., :2])
        acceleration[..., :2] -= self.net_tracking * sway[:, None, :].clamp(-3., 3.) * gate[:, None, None]
        previous = self.load_shift.clone()
        correction = self.net_tracking * (env.net_center - env.cube_position) + self.feedforward * reference_acc
        if self.turn_feedforward:
            tangent = normalize(velocity[..., :2], dim=-1)
            lateral = reference_acc[..., :2] - (reference_acc[..., :2] * tangent).sum(-1, keepdim=True) * tangent
            correction[..., :2] += self.turn_feedforward * lateral
        correction[..., 2] = 0.
        self.load_shift.lerp_(correction.clamp(-.45, .45) * gate[:, None], .035)
        return self.load_shift, (self.load_shift - previous) / env.control_dt

    def distribute(self, position, rotation, corners, acceleration):
        env = self.env
        if self.observer is not None:
            endpoint = self.observer.endpoint
            center, speed = self.observer.center, self.observer.velocity
            relative, velocity = self.observer.extension, self.observer.extension_rate
        else:
            endpoint = env.group.tip_state[..., :3] - env.envs_positions[:, None]
            center, speed = env.net_center, env.net_velocity
            relative = env.group.relative_tip
            velocity = env.group.tip_state[..., 9:12] - env.group.tip_state[..., 6:9]
        chord = position + self.rotate(rotation, self.tether_offset) - endpoint
        extension = chord.norm(dim=-1)
        direction = chord / extension.clamp_min(1e-5)[..., None]
        gravity = self.flight.gravity
        inferred = ((self.flight.force_bias * self.flight.mass * direction).sum(-1)
                    - self.rope_mass * gravity[2] * direction[..., 2]).clamp_min(0.)
        self.corner_estimate.copy_(inferred)
        payload = (self.flight.force_bias[..., 2].sum(-1) * self.flight.mass / gravity[2]
                   - self.net_mass - 4 * self.rope_mass).clamp(0., .35)
        transport = hasattr(env, 'transport_reference')
        if self.observer is not None:
            self.observed_mass.copy_(self.observer.mass)
        elif transport:
            self.observed_mass.fill_(env.cfg.task.target.mass_kg if env.loaded else 0.)
        else:
            self.observed_mass.lerp_(torch.where(env.released, payload, 0.), .035)
        arms = corners - center[:, None]
        along = corners[:, 2] + corners[:, 3] - corners[:, 0] - corners[:, 1]
        across = corners[:, 1] + corners[:, 3] - corners[:, 0] - corners[:, 2]
        normal = normalize(torch.linalg.cross(along, across), dim=-1)
        normal = torch.where(normal[:, 2:] < 0, -normal, normal)
        angular = torch.linalg.cross(normal, (normal - self.previous_normal) / env.control_dt)
        self.normal_rate.lerp_(angular, .22)
        self.previous_normal.copy_(normal)
        step = (env.progress_buf.long() + 1).clamp_max(env.max_episode_length)
        reference_position, reference_velocity, reference_acc = (env.transport_reference if transport else env._reference(step)).unbind(1)
        tracking_acc = (1.5 * (reference_position - center)
                        + 1.1 * (reference_velocity - speed)).clamp(-1.2, 1.2)
        desired = (gravity + reference_acc + tracking_acc) * (self.net_mass + self.observed_mass[:, None])
        bank = reference_acc.clone()
        bank[..., 2] = 0.
        desired_normal = normalize(gravity + self.load_bank * bank, dim=-1)
        moment = (self.attitude_feedback * torch.linalg.cross(normal, desired_normal)
                  - .12 * self.normal_rate).clamp(-.55, .55)
        base = (gravity + acceleration) * self.flight.mass
        if getattr(self.observer,'reduced',None) is not None:
            from omni_drones.controllers.net_indi import reserve_unload
            bounded = reserve_unload(base,direction,self.allocator.previous,self.allocator.step,
                                     self.rope_mass*gravity[2],.85*self.maximum-.001)
            acceleration.add_((bounded-base)/self.flight.mass)
            base = bounded
        along_thrust = (base * direction).sum(-1)
        perpendicular = (base.square().sum(-1) - along_thrust.square()).clamp_min(0.)
        reserve = (.85 * self.maximum).square() - perpendicular
        available = torch.where(reserve >= 0, reserve.clamp_min(0.).sqrt() - along_thrust - self.rope_mass * gravity[2], -1.)
        taut = (extension > self.span - .075) & (direction[..., 2] > .42)
        self.taut.copy_(taut)
        self.available_force.copy_(available)
        if hasattr(self.observer,'anticipate_slack') and not env.conditioning:
            available = self.observer.anticipate_slack(available,self.allocator.previous,self.allocator.step,env.formation)
            if getattr(self.observer,'anticipatory',False):
                available = self.observer.predict_release(extension,direction,self.span,self.allocator,available)
        if self.profile:
            device = torch.device(env.device)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
        planned = getattr(env, 'planned_force', None)
        if self.observer is not None and planned is not None:
            planned = planned * ((self.net_mass + self.observed_mass) / (self.net_mass + .2))[:, None, None]
        prior = planned.norm(dim=-1) if planned is not None else None
        if self.predictive and planned is not None:
            tangent = normalize(reference_velocity,dim=-1)
            braking = (reference_acc*tangent).sum(-1,keepdim=True)<0.
            excess = ((speed-reference_velocity)*tangent).sum(-1,keepdim=True).clamp_min(0.)
            correction = tracking_acc - braking * tangent * excess.clamp_max(.6)
            desired = planned.sum(1)+correction*(self.net_mass+self.observed_mass[:,None])
            moment = torch.linalg.cross(arms,planned).sum(1) + self.attitude_feedback*torch.linalg.cross(normal,env.planned_normal)-.12*self.normal_rate
            target,residual,fallback,self.moment_error,self.prediction = self.allocator.forecast(
                arms,direction,desired,moment,available,taut,prior,relative,velocity)
        else:
            target, residual, fallback = self.allocator.solve(arms, direction, desired, moment, available, taut, prior)
        if self.profile:
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            self.latency.append((time.perf_counter() - begin) * 1000)
        if transport or (self.profile and len(self.latency) % 16 == 1):
            axes = torch.cat((direction, torch.linalg.cross(arms, direction)), dim=-1)
            singular = torch.linalg.svdvals(axes * taut[..., None])
            threshold = .01 * singular[..., :1].clamp_min(1e-5)
            active = singular >= threshold
            self.rank.copy_(active.sum(-1))
            smallest = singular.masked_fill(~active, float('inf')).amin(-1)
            self.condition.copy_(singular[..., 0] / smallest)
        self.corner_force.copy_(target)
        self.residual.copy_(residual)
        self.fallback.copy_(fallback)
        measured = (-env.group.coupling_force * direction).sum(-1) if self.observer is None else (
            (-self.observer.stiffness * relative - self.observer.damping * velocity) * direction).sum(-1)
        self.maximum_error.copy_((inferred - measured).abs().amax(-1))
        if transport:
            gain = (env.progress_buf * env.control_dt / .8).clamp_max(1.)
        else:
            gain = env.released * ((env.progress_buf * env.control_dt - env.first_contact) / .45).clamp(0., 1.)
        deviation = target - inferred
        common = deviation.mean(-1, keepdim=True)
        deviation -= common
        if self.wrench and planned is not None:
            deviation += .25 * common.clamp(-.4, .4)
        margin = self.max_tip - .02 - relative.norm(dim=-1)
        bounded = torch.minimum(deviation.clamp(-.8, .8), (margin * 12).clamp_min(-.8))
        adjust = self.share * bounded[..., None] * direction / self.flight.mass
        trim = .025 * max(0., self.share - 1.) * bounded[..., None] * direction * gain[:, None, None]
        self.corner_trim.lerp_(torch.where(fallback[:, None, None], 0., trim), .12)
        if self.tip_feedback:
            axial = -(relative * direction).sum(-1)
            rate = -(velocity * direction).sum(-1)
            wanted = target / env.group.attachment_stiffness
            axial_error = (axial + .09 * rate - wanted).clamp(-.030, .055)
            lateral_error = relative + axial[..., None] * direction
            feedback = .9 * lateral_error - axial_error[..., None] * direction
            gate = gain if transport else gain * ((env.progress_buf * env.control_dt - 8.8) / .5).clamp(0., 1.)
            target_shift = self.tip_feedback * feedback * gate[:, None, None]
            self.tip_adjustment.lerp_(torch.where(fallback[:, None, None], 0., target_shift), .15)
            self.corner_trim.copy_((self.corner_trim + self.tip_adjustment).clamp(-.12, .12))
        if self.predictive and planned is not None:
            excess = (self.prediction-.09).clamp(0.,.035)
            unload = 45.*excess[...,None]*direction
            if self.method=='damped':
                from omni_drones.controllers.net_indi import stretch_damping
                adjust += stretch_damping(relative,velocity,direction)
            if getattr(self.observer,'compliance','legacy')=='predictive' and not env.conditioning:
                from omni_drones.controllers.net_indi import compliant_transfer
                transfer,predicted = compliant_transfer(relative,velocity,taut,target,self.allocator.step,env.control_dt,
                    self.observer.stiffness,self.observer.damping,env.group.attachment_max_force)
                adjust += transfer
                unload = 55.*(predicted-.095).clamp(0.,.035)[...,None]*direction
                demand = (self.observer.vertical_load-(self.net_mass+self.observed_mass)*gravity[2]).clamp(-2.,2.)
                unload[...,2] -= (unload[...,2].mean(1)-(.35*demand).clamp_min(0.)).clamp_min(0.)[:,None]
            elif self.method in ('sharing','wrench'):
                from omni_drones.controllers.net_indi import share_extension
                adjust += share_extension(relative,velocity,direction,taut)
            return (adjust-unload)*gain[:,None,None]
        return torch.where(fallback[:, None, None], 0., adjust * gain[:, None, None])
