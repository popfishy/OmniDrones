"""Annotate a recorded rollout with an overhead view of the live assembly."""

import numpy as np
from PIL import Image, ImageDraw


def follow_net_camera(env):
    from omni.isaac.core.utils.viewports import set_camera_view

    center = (env.net_center[0] + env.envs_positions[0]).detach().cpu().numpy()
    target = center + np.array([1.1, 0.0, 0.95])
    set_camera_view(eye=(target + np.array([3.6, -8.7, 3.2])).tolist(), target=target.tolist())


def annotate_formation(frame, env, step):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    lower, upper = env.current_min[0], env.current_max[0]
    drones = ((lower[:4] + upper[:4]) / 2).detach().cpu().tolist()
    nodes, _, _, _ = env._link_poses()
    net = nodes[0].cpu().tolist()
    origin_x, origin_y = env.net_center[0, :2].cpu().tolist()
    extent = env.extent[0, 1].item()
    gate = min(env.next_gate[0].item(), 2)
    post_x, post_y = env.gates[gate].cpu().tolist()
    panel_x, panel_y = image.width - 234, 133
    pixels = 47

    def pixel(x, y, _=0):
        return panel_x + (x - origin_x) * pixels, panel_y - (y - origin_y) * pixels

    draw.rounded_rectangle(
        (panel_x - 120, 12, panel_x + 120, 255),
        radius=12,
        fill=(15, 22, 31),
        outline=(115, 141, 156),
    )
    for index in env._post_offsets(gate):
        x, y = pixel(post_x, post_y + index)
        r = pixels * env.post_radius
        if abs(x - panel_x) < 108 and abs(y - panel_y) < 107:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(115, 179, 206))
    for a, b in env.net_edges.cpu().tolist():
        draw.line((pixel(*net[a]), pixel(*net[b])), fill=(95, 222, 196), width=2)
    for index, position in enumerate(drones):
        x, y = pixel(*position)
        draw.line(
            (pixel(*position), pixel(*net[int(env.group.corner_indices[index])])),
            fill=(173, 184, 197),
        )
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(239, 247, 250))
    if env.cargo_mass:
        x, y = pixel(*env.cargo_pos[0].cpu().tolist())
        r = env.cargo_radius * pixels
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, 146, 58))
    draw.text((panel_x - 108, 22), f"TOP VIEW    {step * env.dt:5.1f} s", fill="white")
    draw.text((panel_x - 108, 215), f"Occupied width  {extent:.2f} m", fill="white")
    draw.text(
        (panel_x - 108, 234),
        f"Gate {gate + 1} opening  {env.width_values[gate]:.2f} m",
        fill="white",
    )
    return np.asarray(image)


def annotate_loading(frame, env, step):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    x0, y0 = image.width - 278, 12
    draw.rounded_rectangle((x0, y0, x0 + 264, y0 + 203), 12, fill=(15, 22, 31))
    net_x, _, net_z = env.net_center[0].cpu().tolist()
    ball_x, _, ball_z = env.ball_position[0].cpu().tolist()
    released = env.released[0].item()
    phase = "Suspended"
    if released:
        phase = "Released"
    if env.loaded_at[0].item():
        phase = "Load transferred"
    if env.settled_at[0].item():
        phase = "Carrying load" if env.supporting[0].item() else "Support lost"
    draw.text((x0 + 13, y0 + 11), f"{step * env.dt:.2f} s    {phase}", fill="white")

    def side(x, z):
        return x0 + 132 + (x - net_x) * 58, y0 + 111 - (z - net_z) * 58

    nodes, _, _, _ = env._link_poses()
    net = nodes[0].cpu().tolist()
    for start, end in env.net_edges.cpu().tolist():
        a, b = net[start], net[end]
        draw.line((side(a[0], a[2]), side(b[0], b[2])), fill=(95, 222, 196), width=2)
    cx, cy = side(ball_x, ball_z)
    if x0 + 11 < cx < x0 + 253 and y0 + 50 < cy < y0 + 162:
        rr = 58 * env.ball_radius
        if not released:
            draw.line((cx, max(y0 + 39, cy - 42), cx, cy), fill=(210, 203, 140))
        draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=(255, 146, 58))
    draw.text(
        (x0 + 13, y0 + 170), f"Net speed: {env.forward_speed[0].item():.2f} m/s", fill="white"
    )
    draw.text((x0 + 13, y0 + 186), f"Support: {env.support_force[0, 2].item():.2f} N", fill="white")
    return np.asarray(image)


def trajectory_sample(env):
    row = {"step": int(env.progress_buf[0]), "time_s": float(env.progress_buf[0]) * env.dt}
    for prefix, unit, values in (
        ("p", "m", env.net_center), ("v", "m_s", env.net_velocity),
        ("a_filtered", "m_s2", env.net_acceleration),
        ("p_ref", "m", env.reference_position), ("v_ref", "m_s", env.reference_velocity),
        ("a_ref", "m_s2", env.reference_acceleration),
    ):
        row.update({f"{prefix}_{axis}_{unit}": value for axis, value in zip("xyz", values[0].tolist())})
    clearance = [float(value) if np.isfinite(value) else None for value in env.step_clearance[0].tolist()]
    row.update(
        position_error_m=float(env.position_error[0]), velocity_error_m_s=float(env.velocity_error[0]),
        assembly_width_m=float(env.assembly_width[0]), net_width_m=float(env.net_width[0]),
        net_sag_m=float(env.net_sag[0]), spacing_min_m=float(env.minimum_spacing[0]),
        attachment_m=float(env.attachment_error[0]), passed_gates=int(env.next_gate[0]),
        contact=bool(env.contact[0]), invalid_crossing=bool(env.invalid[0]),
        narrow_clearance_m=clearance[0], wide_clearance_m=clearance[1],
        first_failure_step=int(env.first_failure_step[0]),
        first_failure_code=int(env.first_failure_code[0]),
    )
    if env.cargo_mass:
        row.update({f"cargo_{axis}_m": value for axis, value in zip("xyz", env.cargo_pos[0].tolist())})
    if env.generated:
        roll, pitch, yaw = np.rad2deg(env.requested_attitude[0].tolist())
        entry, exit_time = env.reference.maneuver_times
        time = row['time_s']
        row.update(
            net_speed_m_s=float(env.filtered_velocity[0].norm()),
            net_roll_deg=float(env.net_roll[0].rad2deg()), net_pitch_deg=float(env.net_pitch[0].rad2deg()),
            net_tilt_deg=float(env.actual_tilt[0].rad2deg()), roll_ref_deg=roll, pitch_ref_deg=pitch,
            yaw_ref_deg=yaw, lateral_error_m=float(env.lateral_error[0]),
            left_spacing_m=float(env.side_spacing[0, 0]), right_spacing_m=float(env.side_spacing[0, 1]),
            maximum_rotor_fraction=float(env.rotor_max[0]),
            recovered_at_s=float(env.recovery_step[0]) * env.dt,
            phase='Approach' if time < entry else 'Maneuver' if time <= exit_time else 'Recovery and wide gate',
        )
    if hasattr(env, 'vertical_metrics'):
        for name, value in (
            ('drone_z_m', env.drone_heights), ('tether_error_m', env.tether_offset),
            ('coupling_n', env.group.last_coupling_magnitude),
            ('coupling_limited', env.group.last_coupling_saturated),
        ):
            row.update({f'{name}_{i}': x for i, x in enumerate(value[0].tolist(), 1)})
        row.update({f'rotor_{i}_fraction': x for i, x in enumerate(env.drone.throttle[0].flatten().tolist(), 1)})
        row.update(fore_aft_gap_m=float(env.gap[0, 0]), left_right_gap_m=float(env.gap[0, 1]),
                   fore_aft_ref_m=float(env.gap_reference[0, 0]), left_right_ref_m=float(env.gap_reference[0, 1]),
                   plane_sag_m=float(env.plane_sag[0]), projected_area_m2=float(env.projected_area[0]),
                   inverted_triangle_fraction=float(env.inverted_triangle_fraction[0]),
                   flight_path_angle_deg=float(env.flight_path_angle[0]), filtered_vz_m_s=float(env.filtered_velocity[0, 2]),
                   assembly_ceiling_m=float(env.current_max[0, :, 2].amax()))
    return row


def annotate_trajectory(frame, env, trace):
    if env.generated:
        return annotate_maneuver(frame, env, trace)
    image = Image.fromarray(frame)
    panel = trajectory_panel(env, trace, (160, 73), (2,))
    image.paste(panel, (12, image.height - panel.height - 12))
    return np.asarray(image)


def trajectory_panel(env, trace, size, axes):
    panel = Image.new('RGB', size, (15, 22, 31))
    draw = ImageDraw.Draw(panel)
    teal, orange = (104, 225, 206), (255, 172, 98)
    row = trace[-1]
    draw.text((6, 3), f"{row['time_s']:.2f} s   Gates {row['passed_gates']}/2", fill='white')
    reference = env.reference.sample(np.linspace(0, env.reference.times[-1], 180))[:, 0]
    actual = np.array([[record[f'p_{axis}_m'] for axis in 'xyz'] for record in (*trace[:-1:4], row)])
    floor, ceiling = reference.min(0), reference.max(0)
    for index, axis in enumerate(axes):
        top = 16 + index * 29
        chart = Image.new('RGB', (size[0] - 37, 25), (25, 36, 47))
        plot = ImageDraw.Draw(chart)
        spread = max(1.5, ceiling[axis] - floor[axis])

        def pixels(points):
            x = 3 + (points[:, 0] - floor[0]) / max(0.1, ceiling[0] - floor[0]) * (chart.width - 7)
            y = 12 - (points[:, axis] - (floor[axis] + ceiling[axis]) / 2) * 20 / spread
            return list(zip(x, y))

        plot.line(pixels(reference), fill=teal, width=1)
        plot.line(pixels(actual), fill=orange, width=2)
        panel.paste(chart, (32, top))
        draw.text((6, top + 6), 'Top' if axis == 1 else 'Side', fill='white')
    legend_y = 17 + len(axes) * 29
    draw.text((6, legend_y), 'Reference', fill=teal)
    draw.text((69, legend_y), 'Measured', fill=orange)
    if len(axes) == 1:
        if row['first_failure_code']:
            reason = env.metric_failures[row['first_failure_code'] - 1].replace('_', ' ')
            failure_time = row['first_failure_step'] * env.dt
            draw.text((6, legend_y + 12), f'{reason} at {failure_time:.2f} s', fill=orange)
        else:
            draw.text((6, legend_y + 12), f"Position error {row['position_error_m']:.2f} m", fill='white')
    return panel

def annotate_maneuver(frame, env, trace):
    image = Image.fromarray(frame)
    row = trace[-1]
    vertical = 'filtered_vz_m_s' in row
    panel = trajectory_panel(env, trace, (224, 131) if vertical else (199, 110), (1, 2))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 88), row['phase'], fill='white')
    if vertical:
        draw.text((6, 100), f"Vz {row['filtered_vz_m_s']:+.2f}/{row['v_ref_z_m_s']:+.2f} m/s   P {row['net_pitch_deg']:+.1f}° R {row['net_roll_deg']:+.1f}°", fill='white')
        draw.text((6, 112), f"Height F-R {row['fore_aft_gap_m']:+.2f}  L-R {row['left_right_gap_m']:+.2f} m", fill='white')
    else:
        draw.text((6, 100), f"Speed {row['net_speed_m_s']:.2f} m/s   Error {row['position_error_m']:.2f} m", fill='white')
    image.paste(panel, (12, image.height - panel.height - 12))
    draw_assembly_inset(ImageDraw.Draw(image), image.width, env, row)
    return np.asarray(image)


def draw_assembly_inset(draw, width, env, row):
    nodes, _, ropes, _ = env._link_poses()
    drones = ((env.current_min[0, :4] + env.current_max[0, :4]) / 2).cpu().numpy()
    nodes, ropes = nodes[0].cpu().numpy(), ropes[0].cpu().numpy()
    center = env.net_center[0].cpu().numpy()
    x0, z0 = width - 126, 129
    draw.rounded_rectangle((width - 240, 12, width - 12, 225), 10, fill=(15, 22, 31))

    def projection(position):
        x, y, z = position - center
        return x0 + 48 * (0.86 * x + 0.52 * y), z0 - 48 * (z + 0.27 * x - 0.42 * y)

    for a, b in env.net_edges.tolist():
        draw.line((projection(nodes[a]), projection(nodes[b])), fill=(104, 225, 206), width=2)
    for drone, rope, corner in zip(drones, ropes, env.group.corner_indices.tolist()):
        draw.line([projection(point) for point in [drone, *rope, nodes[corner]]], fill=(202, 216, 223), width=2)
        x, y = projection(drone)
        draw.ellipse((x - 5, y - 4, x + 5, y + 4), fill=(248, 249, 247))
    if env.cargo_mass:
        x, y = projection(env.cargo_pos[0].cpu().numpy())
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=(255, 172, 98))
    if 'filtered_vz_m_s' in row:
        heights = ' '.join(f"{row[f'drone_z_m_{agent}']:.2f}" for agent in range(1, 5))
        draw.text((width - 230, 181), f'Drone heights {heights} m', fill='white')
    draw.text((width - 230, 193), f"Tether deviation {row['attachment_m']:.3f} m", fill='white')
    if row['first_failure_code']:
        reason = env.metric_failures[row['first_failure_code'] - 1].replace('_', ' ')
        status = f"{reason} at {row['first_failure_step'] * env.dt:.2f} s"
    elif row.get('assembly_ceiling_m', 0) > 8.0:
        status = f"8 m ceiling exceeded ({row['assembly_ceiling_m']:.3f} m)"
    elif row['recovered_at_s']:
        status = f"Recovered at {row['recovered_at_s']:.2f} s"
    else:
        status = 'Measured assembly'
    draw.text((width - 230, 205), status, fill=(255, 172, 98))
