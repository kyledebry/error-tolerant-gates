module D52ReturnChannel

using LinearAlgebra

# Full spin-plus-driven-COM Lindblad evolution. In the position DVR, photon
# displacements are diagonal and secular spin jumps are weighted permutations.
# Isotropic emission integrates exactly to sinc(k*(x-x')); it is an average of
# dissipators, never an average of opposite displacement amplitudes.

function motion!(rho, U, work, perm)
    n = size(U, 1)
    mul!(reshape(work,n,:), U, reshape(rho,n,:))
    permutedims!(perm, work, (3,2,1,4))
    mul!(reshape(work,n,:), conj(U), reshape(perm,n,:))
    permutedims!(rho, work, (3,2,1,4))
    nothing
end

function diagonal!(rho, phases)
    n = size(rho,1)
    @inbounds for t in 1:36, y in 1:n, s in 1:36, x in 1:n
        rho[x,s,y,t] *= phases[x,s]*conj(phases[y,t])
    end
end

function kernels(x, eta, operators; recoil=true, coherent=true, rayleigh=false)
    n = length(x)
    K = zeros(ComplexF64,n,n,6,6,5,2,2)
    signs = (-1.,1.) ./ sqrt(2.)
    @inbounds for b in 1:2, c in 1:2, d in 1:5, m in 1:6, l in 1:6
        (!coherent && b!=c || rayleigh && d!=3) && continue
        z = sum(operators[m,b,q,d]*conj(operators[l,c,q,d]) for q in 1:3)
        abs(z)<1e-16 && continue
        for y in 1:n, a in 1:n
            recoil_factor = recoil ? sinc(eta*(x[a]-x[y])/pi) *
                cis(eta*(signs[b]*x[a]-signs[c]*x[y])) : 1.0+0im
            K[a,y,m,l,d,b,c] = z*recoil_factor
        end
    end
    K
end

function update_kernel!(K,R,base,u,branching)
    fill!(K,0)
    @inbounds for c in 1:2, b in 1:2
        scale = branching*u[b]*conj(u[c])*1e-6
        abs(scale)<1e-30 && continue
        @views @. K += scale*base[:,:,:,:,:,b,c]
    end
    n = size(R,1)
    @inbounds for m in 1:6, x in 1:n
        R[x,m] = real(sum(K[x,x,m,m,d] for d in 1:5))
    end
end

function dissipator!(out,rho,K,R)
    n = size(rho,1)
    @inbounds for t in 1:36, s in 1:36
        m1,m2 = div(s-1,6)+1,mod(s-1,6)+1
        l1,l2 = div(t-1,6)+1,mod(t-1,6)+1
        for y in 1:n, x in 1:n
            out[x,s,y,t] = -.5*(R[x,m1]+R[x,m2]+R[y,l1]+R[y,l2])*rho[x,s,y,t]
        end
    end
    @inbounds for d in -2:2, t in 1:36, s in 1:36
        m1,m2 = div(s-1,6)+1,mod(s-1,6)+1
        l1,l2 = div(t-1,6)+1,mod(t-1,6)+1
        if 1<=m1-d<=6 && 1<=l1-d<=6
            a,b = s-6d,t-6d
            for y in 1:n, x in 1:n
                out[x,a,y,b] += K[x,y,m1,l1,d+3]*rho[x,s,y,t]
            end
        end
        if 1<=m2-d<=6 && 1<=l2-d<=6
            a,b = s-d,t-d
            for y in 1:n, x in 1:n
                out[x,a,y,b] += K[x,y,m2,l2,d+3]*rho[x,s,y,t]
            end
        end
    end
end

function dissipation!(rho, dt, K, R, work, derivative)
    dissipator!(derivative,rho,K,R)
    @. work = rho+dt/2*derivative
    dissipator!(derivative,work,K,R)
    @. rho += dt*derivative
end

function return_count(rho,R)
    n = size(rho,1)
    sum(real(rho[x,s,x,s])*(R[x,div(s-1,6)+1]+R[x,mod(s-1,6)+1]) for s in 1:36,x in 1:n)
end

function local_channel(rho, E)
    out, work = similar(rho),similar(rho)
    for l2 in 1:6,m2 in 1:6
        idx = m2:6:36; jdx=l2:6:36
        work[idx,jdx] .= reshape(E*vec(rho[idx,jdx]),6,6)
    end
    for l1 in 1:6,m1 in 1:6
        idx = (6m1-5):6m1; jdx=(6l1-5):6l1
        out[idx,jdx] .= reshape(E*vec(work[idx,jdx]),6,6)
    end
    out
end

"""Evolve arbitrary return rates, including multiple scattering and no-jump filtering.

The gate trajectory arrays are integrated externally at high resolution. Exact
linear-force propagators factor into position kicks and free oscillator motion.
Strang splitting isolates its time-discretization error for convergence checks.
"""
function simulate(operators, initial, target, times, alpha, area, intensity_area,
        amplitudes, beatphase, segment_edges;
        n_cutoff=28, steps_per_loop=1024, omega=2pi*1.801,
        eta=.044, rate_amplitudes=[1.,1.], branching=.05869,
        chi=[.2,.2], compensation_area=0., recoil=true, coherent=true,
        rayleigh=false, rate_scale=1., echo_matrix=Matrix{ComplexF64}(I,6,6))
    BLAS.set_num_threads(1)
    n = n_cutoff
    a = diagm(1=>sqrt.(collect(1.:n-1)))
    eig = eigen(Symmetric(a+a'))
    x,T = eig.values,eig.vectors
    free(t) = ComplexF64.(T'*Diagonal(cis.(-omega*t.*collect(0:n-1)))*T)
    amp = eig.vectors[1,:]*transpose(initial)
    rho = reshape(vec(amp)*vec(amp)',n,36,n,36)
    work,perm,derivative = similar(rho),similar(rho),similar(rho)
    base = kernels(x,eta,operators;recoil,coherent,rayleigh)
    K = zeros(ComplexF64,n,n,6,6,5)
    R = zeros(Float64,n,6)
    m = 2.5 .- collect(0:5)
    M = [m[div(s-1,6)+1]+m[mod(s-1,6)+1] for s in 1:36]
    Q = [m[div(s-1,6)+1]^2+m[mod(s-1,6)+1]^2 for s in 1:36]
    spin_echo = kron(echo_matrix,echo_matrix)
    phases = zeros(ComplexF64,n,36)
    free_cache = Dict{Float64,Matrix{ComplexF64}}()
    interpolator(values,t) = begin
        h = times[2]-times[1]
        i = clamp(floor(Int,(t-times[1])/h)+1,1,length(times)-1)
        f = (t-times[i])/h
        (1-f)*values[i]+f*values[i+1]
    end
    integrated_intensity(t) = [interpolator(view(intensity_area,:,b),t) for b in 1:2]
    function update(t)
        u = [rate_amplitudes[b]*sqrt(max(0.,interpolator(view(amplitudes,:,b),t))) for b in 1:2]
        u = ComplexF64.(u)*sqrt(rate_scale)
        u[2] *= cis(interpolator(beatphase,t))
        update_kernel!(K,R,base,u,branching)
    end
    total_count,max_top = 0.,0.
    total_tensor_area = 0.
    for loop in 1:2
        println("D5/2 returns: loop $loop, cutoff $n, $steps_per_loop steps/loop, rate scale $rate_scale"); flush(stdout)
        motion!(rho,free(times[1]),work,perm)
        for section in 1:length(segment_edges)-1
            lo,hi = segment_edges[section:section+1]
            steps = max(1,ceil(Int,(hi-lo)/(segment_edges[3]-segment_edges[2])*steps_per_loop))
            grid = range(lo,hi;length=steps+1)
            dt = step(grid)
            U = get!(free_cache,round(dt;digits=12)) do
                free(dt)
            end
            for k in 1:steps
                ta,tb = grid[k:k+1]
                if rate_scale>0
                    update(ta)
                    total_count += dt/2*return_count(rho,R)
                    dissipation!(rho,dt/2,K,R,work,derivative)
                end
                al,ar = interpolator(alpha,ta),interpolator(alpha,tb)
                beta = cis(-omega*ta)*(ar-al)
                geometric = interpolator(area,tb)-interpolator(area,ta)-imag(conj(al)*(ar-al))
                pend = -real(beta)/sin(omega*dt)
                pstart = imag(beta)-pend*cos(omega*dt)
                correction = geometric-pend*pstart*sin(omega*dt)
                tensor_area = dot(chi,integrated_intensity(tb)-integrated_intensity(ta))
                @inbounds for s in 1:36, j in 1:n
                    phases[j,s] = cis(M[s]*pstart*x[j])
                end
                diagonal!(rho,phases)
                motion!(rho,U,work,perm)
                @inbounds for s in 1:36, j in 1:n
                    phases[j,s] = cis(M[s]*pend*x[j]+M[s]^2*correction+Q[s]*tensor_area)
                end
                diagonal!(rho,phases)
                if rate_scale>0
                    update(tb)
                    dissipation!(rho,dt/2,K,R,work,derivative)
                    total_count += dt/2*return_count(rho,R)
                end
                if k%64==0 || k==steps
                    mot = sum(rho[:,s,:,s] for s in 1:36)
                    top = real(tr(T[end-3:end,:]*mot*T[end-3:end,:]'))
                    max_top = max(max_top,top)
                end
            end
        end
        motion!(rho,free(-times[end]),work,perm)
        total_tensor_area += dot(chi,integrated_intensity(times[end])-integrated_intensity(times[1]))
        # Physical echo, with its deterministic phase convention, then undo
        # the same rotation after loop 2 to express the output in its toggling frame.
        # The signed permutation avoids a dense spin transformation.
        p = [argmax(abs.(spin_echo[:,s])) for s in 1:36]
        z = [spin_echo[p[s],s] for s in 1:36]
        for t in 1:36,s in 1:36
            @views work[:,p[s],:,p[t]] .= z[s]*conj(z[t]).*rho[:,s,:,t]
        end
        copyto!(rho,work)
    end
    internal = [sum(rho[x,s,x,t] for x in 1:n) for s in 1:36,t in 1:36]
    # All post-gate photon kicks commute with the final motional trace.
    if compensation_area>0
        time = compensation_area/chi[1]
        H = -chi[1]*Diagonal(m.^2)
        ident = Matrix{ComplexF64}(I,6,6)
        liouvillian = -im*(kron(ident,H)-kron(transpose(H),ident))
        for d in 1:5,q in 1:3
            rayleigh && d!=3 && continue
            C = zeros(ComplexF64,6,6)
            for i in 1:6
                j = i-(d-3)
                if 1<=j<=6
                    C[j,i] = sqrt(branching*rate_scale*1e-6)*rate_amplitudes[1]*operators[i,1,q,d]
                end
            end
            loss = C'*C
            liouvillian .+= kron(conj(C),C)-.5kron(ident,loss)-.5kron(transpose(loss),ident)
        end
        internal = local_channel(internal,exp(time*liouvillian))
        total_tensor_area += compensation_area
        # Diagnostic expected event count for this very short single-beam pulse.
        rates = [sum(abs2(operators[i,1,q,d]) for q in 1:3,d in 1:5 if !rayleigh || d==3) for i in 1:6]
        total_count += time*branching*rate_scale*1e-6*rate_amplitudes[1]^2 *
            sum(real(internal[s,s])*(rates[div(s-1,6)+1]+rates[mod(s-1,6)+1]) for s in 1:36)
    end
    # Remove the deterministic tensor rotation with one fixed calibration.
    # Its unwrapped phase was retained throughout every dissipative step.
    finalphase = cis.(-total_tensor_area.*Q)
    internal .*= finalphase*finalphase'
    Dict("rho_internal"=>internal,"return_count"=>total_count,
         "trace"=>real(tr(internal)),"maximum_top_four_population"=>max_top,
         "tensor_area_rad"=>total_tensor_area)
end

end
