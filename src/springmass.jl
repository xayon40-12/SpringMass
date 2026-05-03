module springmass

using GLMakie
using LinearAlgebra

export main

# ==========================================
# 1. Physics Engine Helpers
# ==========================================

function spring_force(pa, va, pb, vb, L0, k, c)
    dp = pa - pb
    dv = va - vb
    dist = norm(dp)

    # Prevent division by zero if masses perfectly overlap
    if dist < 1.0e-12
        return [0.0, 0.0]
    end

    dir = dp / dist
    # Hooke's Law (Stiffness)
    fs = -k * (dist - L0) * dir
    # Critical Damping strictly along the spring direction
    fd = -c * dot(dv, dir) * dir

    return fs + fd
end

function compute_net_forces(P_flat, V_flat, anchor, k, c, L0_tri, L0_anchor, attached, air_damping, ground_damping, ground_stiffness, g)
    # Unpack flat 6-element vectors into 2D coordinates
    p1, p2, p3 = P_flat[1:2], P_flat[3:4], P_flat[5:6]
    v1, v2, v3 = V_flat[1:2], V_flat[3:4], V_flat[5:6]

    f1, f2, f3 = zeros(2), zeros(2), zeros(2)

    # A. Springs forming the outer triangle
    f12 = spring_force(p1, v1, p2, v2, L0_tri, k, c)
    f1 += f12; f2 -= f12

    f23 = spring_force(p2, v2, p3, v3, L0_tri, k, c)
    f2 += f23; f3 -= f23

    f31 = spring_force(p3, v3, p1, v1, L0_tri, k, c)
    f3 += f31; f1 -= f31

    if attached
        # B. Springs connecting to the central Anchor (Anchor velocity is exactly 0)
        v_anchor = [0.0, 0.0]
        f1 += spring_force(p1, v1, anchor, v_anchor, L0_anchor, k, c)
        f2 += spring_force(p2, v2, anchor, v_anchor, L0_anchor, k, c)
        f3 += spring_force(p3, v3, anchor, v_anchor, L0_anchor, k, c)
    end
    # air damping
    f1 -= air_damping * v1
    f2 -= air_damping * v2
    f3 -= air_damping * v3
    # gravity
    f1[2] -= g
    f2[2] -= g
    f3[2] -= g
    # walls
    for i in 1:2
        a = mod1(i, 2)
        b = 3 - a
        for (f, p, v) in zip([f1, f2, f3], [p1, p2, p3], [v1, v2, v3])
            depth = max(-20 - p[b], 0) + min(20 - p[b], 0)
            sd = abs(sign(depth))
            f[b] += ground_stiffness * depth
            f[a] += -ground_damping * sd * v[a]
            f[b] += -ground_damping * sd * v[b]
        end
    end

    return [f1; f2; f3]
end

# ==========================================
# 2. JFNK Solver with Jacobi Preconditioner
# ==========================================

# Implicit Midpoint (Single-Stage Gauss-Legendre) Residual
function gl1_residual(V_mid, P_curr, V_curr, anchor, dt, k, c, L0_tri, L0_anchor, m, attached, air_damping, ground_damping, ground_stiffness, g)
    # P_mid = P_n + (dt/2) * V_mid
    P_mid = P_curr + (dt / 2.0) * V_mid

    # Evaluate forces at the midpoint
    F_mid = compute_net_forces(P_mid, V_mid, anchor, k, c, L0_tri, L0_anchor, attached, air_damping, ground_damping, ground_stiffness, g)

    # Residual: V_mid - V_n - (dt/(2m)) * F_mid = 0
    return V_mid - V_curr - (dt / (2.0 * m)) * F_mid
end

# Matrix-Free extraction of the Jacobian Diagonal for preconditioning
function compute_jacobi_diagonal(F_residual, x)
    n = length(x)
    D = zeros(n)
    F_base = F_residual(x)
    epsilon = 1.0e-8 * (1.0 + norm(x))

    for i in 1:n
        x_pert = copy(x)
        x_pert[i] += epsilon
        F_pert = F_residual(x_pert)
        # J_ii ≈ (F(x + eps*e_i) - F(x)) / eps
        D[i] = (F_pert[i] - F_base[i]) / epsilon
    end
    return D
end

# Inner Preconditioned Conjugate Gradient Loop
function jfnk_pcg(F_residual, x_current, J_diag; tol = 1.0e-5, max_iter = 2)
    r0 = -F_residual(x_current)

    # Jacobi Preconditioner: M^-1 = inv(diag(J))
    # We use max to prevent division by zero in highly dynamic states
    apply_M(x) = x ./ max.(J_diag, 1.0e-12)

    z_pcg = apply_M(r0)
    p = copy(z_pcg)
    dx = zero(x_current)
    r = copy(r0)

    epsilon = 1.0e-8 * (1.0 + norm(x_current))

    for k in 1:max_iter
        # Matrix-free directional derivative
        F_perturbed = F_residual(x_current + epsilon * p)
        F_current = F_residual(x_current)
        v = (F_perturbed - F_current) / epsilon

        p_v = dot(p, v)
        if abs(p_v) < 1.0e-14
            break # Safety break for extreme stiffness numerical zeros
        end

        alpha = dot(r, z_pcg) / p_v
        dx = dx + alpha * p
        r_new = r - alpha * v

        if norm(r_new) < tol
            break
        end

        # Apply preconditioner
        z_new = apply_M(r_new)

        beta = dot(r_new, z_new) / dot(r, z_pcg)
        p = z_new + beta * p
        r = r_new
        z_pcg = z_new
    end
    return dx
end

# Outer Newton Loop
function newton_solve(F_residual, x_guess; tol = 1.0e-5, max_newton = 2)
    x = copy(x_guess)
    for i in 1:max_newton
        err = norm(F_residual(x))
        if err < tol
            return x
        end

        # 1. Dynamically compute preconditioner geometry
        J_diag = compute_jacobi_diagonal(F_residual, x)

        # 2. Solve for Newton step
        dx = jfnk_pcg(F_residual, x, J_diag)
        x = x + dx
    end
    return x
end

# ==========================================
# 3. GLMakie Interactive Application
# ==========================================

function main()
    # Fixed Physics Parameters
    m = 1.0
    dt = 1.0e-3
    R = 5.0
    L0_anchor = R
    L0_tri = sqrt(3) * R

    # Initialize State Geometry (Equilateral triangle)
    theta1, theta2, theta3 = 0.0, 2pi / 3, 4pi / 3
    P_curr = [
        R * cos(theta1), R * sin(theta1),
        R * cos(theta2), R * sin(theta2),
        R * cos(theta3), R * sin(theta3),
    ]
    V_curr = zeros(6)

    # --- UI Setup ---
    fig = Figure(size = (800, 800))
    ax = Axis(
        fig[1, 1], aspect = DataAspect(), limits = (-20, 20, -20, 20),
        title = "Implicit Midpoint JFNK Simulator"
    )

    # Labels
    Label(fig[2, 1], "Hold space to anchor to the red point.", tellwidth = false)

    # Slider from 10^1 to 10^7
    sg = SliderGrid(
        fig[3, 1],
        (label = "Stiffness (k)", range = 10.0 .^ range(1, 7, length = 1000), startvalue = 0.25e6, format = x -> "$(round(x, digits = 1))"),
        (label = "Air dapming (c)", range = 10.0 .^ range(-1, 3, length = 1000), startvalue = 1.0e0, format = x -> "$(round(x, digits = 1))"),
        (label = "Ground dapming (c)", range = 10.0 .^ range(-1, 3, length = 1000), startvalue = 1.0e1, format = x -> "$(round(x, digits = 1))"),
        (label = "Ground stiffness (c)", range = 10.0 .^ range(-1, 7, length = 1000), startvalue = 0.25e6, format = x -> "$(round(x, digits = 1))"),
        (label = "Gravity", range = 10.0 .^ range(-1, 7, length = 1000), startvalue = 1.0e2, format = x -> "$(round(x, digits = 1))")
    )
    k_obs = sg.sliders[1].value

    # Observables for rendering shapes
    anchor_obs = Observable(Point2f(0.0, 0.0))
    p1_obs = Observable(Point2f(P_curr[1], P_curr[2]))
    p2_obs = Observable(Point2f(P_curr[3], P_curr[4]))
    p3_obs = Observable(Point2f(P_curr[5], P_curr[6]))

    # Draw Springs
    lines!(ax, @lift([$anchor_obs, $p1_obs]), color = :gray, linewidth = 2)
    lines!(ax, @lift([$anchor_obs, $p2_obs]), color = :gray, linewidth = 2)
    lines!(ax, @lift([$anchor_obs, $p3_obs]), color = :gray, linewidth = 2)
    lines!(ax, @lift([$p1_obs, $p2_obs, $p3_obs, $p1_obs]), color = :blue, linewidth = 3)

    # Draw Masses
    scatter!(ax, anchor_obs, color = :red, markersize = 20)
    scatter!(ax, @lift([$p1_obs, $p2_obs, $p3_obs]), color = :black, markersize = 15)

    # --- Mouse Tracking ---
    on(events(ax.scene).mouseposition) do mp
        # Convert screen pixels to data coordinates
        pos = mouseposition(ax.scene)
        anchor_obs[] = Point2f(pos)
    end

    display(fig)

    # --- Physics Loop ---
    return @async while isopen(fig.scene)
        # Pull current user inputs
        k_val = k_obs[]
        c_val = 2.0 * sqrt(k_val * m) # Maintain critical damping mathematically
        anchor_val = [anchor_obs[][1], anchor_obs[][2]]
        attached = ispressed(fig, Keyboard.space)
        air_damping = sg.sliders[2].value[]
        ground_damping = sg.sliders[3].value[]
        ground_stiffness = sg.sliders[4].value[]
        g = sg.sliders[5].value[]

        # Build residual closure function for Newton
        res_func = (V) -> gl1_residual(V, P_curr, V_curr, anchor_val, dt, k_val, c_val, L0_tri, L0_anchor, m, attached, air_damping, ground_damping, ground_stiffness, g)

        # Solve for V_mid using JFNK (using V_curr as initial guess)
        V_mid = newton_solve(res_func, V_curr)

        # Update physical state using Implicit Midpoint definitions
        P_curr = P_curr + dt * V_mid
        V_curr = 2.0 * V_mid - V_curr

        # Push new state to UI
        p1_obs[] = Point2f(P_curr[1], P_curr[2])
        p2_obs[] = Point2f(P_curr[3], P_curr[4])
        p3_obs[] = Point2f(P_curr[5], P_curr[6])

        # Pace the loop to roughly match the timestep
        sleep(dt)
    end
end

end # module springmass
