export eigensystem_corrected, chemical_potential, ldos_anisotropic, ldos_anisotropic_map2d

using FuzzifiED


function eigensystem_corrected(
    ne::Integer,
    nm::Integer,
    bs::Basis,
    tms_hmt::Terms,
    interaction::AbstractVector{<:Real},
    nbr_qp::Integer,
    charge_qp::Rational;
    full::Bool=false,
)
    hmt_mat = OpMat{Float64}(Operator(bs, tms_hmt); disp_std=false)
    if bs.dim < 100 || full
        enrg, st = eigen(Hermitian(Matrix(hmt_mat)))
    else
        enrg, st = GetEigensystem(hmt_mat, 10; disp_std=false)
    end

    enrg_corrected = enrg .- BackgroundCorrection(ne, nm, interaction, nbr_qp, charge_qp)
    p = sortperm(enrg_corrected)
    enrg_corrected = enrg_corrected[p]
    st = st[:,p];

    return enrg_corrected, st
end


function chemical_potential(
    ne::Integer,
    nm::Integer,
    tms_hmt_mu::Terms,
    interaction::AbstractVector{<:Real},
    nbr_qp::Integer,
    charge_qp::Rational,
)
    if ne == nm
        return 0.59 # fitted value for IQH (in absence of full spin/valley simulation)
    end

    qnd = [GetNeQNDiag(nm)]
    cfs_extract = Confs(1 * nm, [ne - 1], qnd)
    bs_extract = Basis(cfs_extract)
    println("Electron extraction HS dim = $(bs_extract.dim)")

    e0_extract = eigensystem_corrected(
        ne-1, nm, bs_extract, tms_hmt_mu, interaction, nbr_qp - denominator(charge_qp), charge_qp)[1][1]

    cfs_add = Confs(1 * nm, [ne + 1], qnd)
    bs_add = Basis(cfs_add)
    println("Electron addition HS dim = $(bs_add.dim)")

    e0_add = eigensystem_corrected(
        ne+1, nm, bs_add, tms_hmt_mu, interaction, nbr_qp + denominator(charge_qp), charge_qp)[1][1]
        
    return (e0_add - e0_extract)/2
end


function _ldos_setup(
    ne::Integer,
    nm::Integer,
    bias::Integer,
    interaction_pspot::AbstractVector{<:Real},
    impurity_pot::AbstractVector{<:Real};
    field::Real=0.0,
    nbr_qp::Integer=0,
    charge_qp::Rational=1//1,
)
    bias in (-1,1) || throw(ArgumentError("Bias only takes input in (-1,1) and signifies the direction of the tunnelling electron."))

    qnd = [GetNeQNDiag(1 * nm)]
    bs = Basis(Confs(1 * nm, [ne], qnd))
    bs_tunneling = Basis(Confs(1 * nm, [ne + bias], qnd))

    fermion_op = Vector{Operator}(undef, nm)
    for k in 1:nm
        fermion_op[k] = Operator(bs, bs_tunneling, [Term(1, [(bias == 1) ? 1 : 0 , nm - k + 1])]; red_q=0)
    end

    tms_impurity_isotropic = get_onebody_terms(nm, impurity_pot)
    tms_linear_field = get_onebody_terms(nm, field*linear_field_pot(nm); theta=pi/2, phi=0)

    tms_hmt_isotropic = SimplifyTerms(
        GetDenIntTerms(nm, 1, 0.5 .* interaction_pspot) + tms_impurity_isotropic)
    mu = bias*chemical_potential(ne, nm, tms_hmt_isotropic, interaction_pspot, nbr_qp, charge_qp)

    tms_hmt_notip = SimplifyTerms(tms_hmt_isotropic + tms_linear_field)

    return (bs=bs, bs_tunneling=bs_tunneling, fermion_op=fermion_op,
            tms_hmt_notip=tms_hmt_notip, mu=mu)
end


function ldos_anisotropic(
    ne::Integer,
    nm::Integer,
    bias::Integer,
    thetas::AbstractVector{<:Real},
    phi::Real,
    interaction_pspot::AbstractVector{<:Real},
    impurity_pot::AbstractVector{<:Real};
    tip_pot::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
    field::Real=0.0,
    nbr_qp::Integer=0,
    charge_qp::Rational=1//1,
    width::Real=0.01,
    enrg_res::Real=0.001,
)
    setup = _ldos_setup(ne, nm, bias, interaction_pspot, impurity_pot;
        field=field, nbr_qp=nbr_qp, charge_qp=charge_qp)
    bs = setup.bs
    bs_tunneling = setup.bs_tunneling
    fermion_op = setup.fermion_op
    tms_hmt_notip = setup.tms_hmt_notip
    mu = setup.mu

    ms = (nm-1):-2:-(nm-1)
    wf_matrix = zeros(Complex, length(ms), length(thetas))
    for k in eachindex(ms)
        wf_matrix[k,:] = computeYQQm.(nm, nm - k,thetas, phi)
    end

    enrg_tunneling_corrected = zeros(Real, bs_tunneling.dim, length(thetas))
    overlaps = zeros(Complex, bs_tunneling.dim, length(thetas))
    if tip_pot === nothing
        tms_hmt = tms_hmt_notip

        enrg_initial, st_initial = eigensystem_corrected(
                ne, nm, bs, tms_hmt, interaction_pspot, nbr_qp, charge_qp)

        enrg_tunneling, st_tunneling = eigensystem_corrected(
                ne + bias, nm, bs_tunneling, tms_hmt, interaction_pspot, nbr_qp + bias*denominator(charge_qp), charge_qp, full=true)

        enrg_tunneling_corrected .= enrg_tunneling .- enrg_initial[1] .- mu

        GS_tunneling = zeros(bs_tunneling.dim, length(ms))
        for j in eachindex(ms)    
            GS_tunneling[:,j] = fermion_op[j] * st_initial[:,1]
        end
        overlaps = (st_tunneling' * GS_tunneling) * wf_matrix
    else
        for i in eachindex(thetas)
            tms_tip = get_onebody_terms(nm, tip_pot[:, i]; theta=thetas[i], phi=phi)
            tms_hmt = SimplifyTerms(tms_hmt_notip + tms_tip)

            enrg_initial, st_initial = eigensystem_corrected(
                ne, nm, bs, tms_hmt, interaction_pspot, nbr_qp, charge_qp)

            enrg_tunneling, st_tunneling = eigensystem_corrected(
                ne + bias, nm, bs_tunneling, tms_hmt, interaction_pspot, nbr_qp + bias*denominator(charge_qp), charge_qp, full=true)

            GS_tunneling = zeros(bs_tunneling.dim, length(ms))
            for j in eachindex(ms)    
                GS_tunneling[:,j] = fermion_op[j] * st_initial[:,1]
            end

            overlaps[:, i] = (st_tunneling' * GS_tunneling) * wf_matrix[:, i]
            enrg_tunneling_corrected[:, i] = enrg_tunneling .- enrg_initial[1] .- mu
        end
    end

    enrg_min = minimum(enrg_tunneling_corrected)
    enrg_max = maximum(enrg_tunneling_corrected)
    enrg_spread = (enrg_max - enrg_min)/10

    enrg_range = -(enrg_max + 1enrg_spread):enrg_res:-(enrg_min - 1enrg_spread)
    dist_range = sqrt((nm-1)/2)*thetas

    LDOS = 1/(width*sqrt(2*π)) .* dropdims(sum(
            exp.(-1/(2width^2) .*(reshape(enrg_range, 1, 1, :) .+ enrg_tunneling_corrected).^2
                ) .* abs.(overlaps).^2, dims=1), dims=1)'

    return enrg_range, dist_range, LDOS
end


function _list_energies(energies)
    length(energies) <= 8 && return join(fmt.(energies), ", ")
    return "$(length(energies)) values from $(fmt(minimum(energies))) to $(fmt(maximum(energies)))"
end


# `energies = nothing` picks the nbr_peaks peaks nearest the Fermi level, which
# is only well defined at nu = 1 where the sector reached by tunnelling holds
# one state per orbital.
function ldos_anisotropic_map2d(
    ne::Integer,
    nm::Integer,
    bias::Integer,
    r_max::Real,
    dr::Real,
    energies::Union{Nothing,AbstractVector{<:Real}},
    interaction_pspot::AbstractVector{<:Real},
    impurity_pot::AbstractVector{<:Real};
    field::Real=0.0,
    nbr_qp::Integer=0,
    charge_qp::Rational=1//1,
    width::Real=0.01,
    phi_offset::Real=0.0,
    nbr_peaks::Integer=4,
)
    r_max > 0 || throw(ArgumentError("r_max must be positive."))
    dr > 0 || throw(ArgumentError("dr must be positive."))
    width > 0 || throw(ArgumentError("width must be positive."))
    if energies === nothing
        ne == nm || throw(ArgumentError(
            "Peaks can only be picked automatically at nu = 1 (ne == nm), where the sector reached by tunnelling holds one state per orbital. At any other filling the sector is large and most of its poles carry negligible weight, so `energies` has to be given explicitly."))
        nbr_peaks >= 1 || throw(ArgumentError("nbr_peaks must be at least 1."))
    else
        isempty(energies) && throw(ArgumentError("energies must not be empty."))
    end

    setup = _ldos_setup(ne, nm, bias, interaction_pspot, impurity_pot;
        field=field, nbr_qp=nbr_qp, charge_qp=charge_qp)
    bs_tunneling = setup.bs_tunneling
    tms_hmt = setup.tms_hmt_notip

    enrg_initial, st_initial = eigensystem_corrected(
            ne, nm, setup.bs, tms_hmt, interaction_pspot, nbr_qp, charge_qp)

    enrg_tunneling, st_tunneling = eigensystem_corrected(
            ne + bias, nm, bs_tunneling, tms_hmt, interaction_pspot, nbr_qp + bias*denominator(charge_qp), charge_qp, full=true)

    GS_tunneling = zeros(Float64, bs_tunneling.dim, nm)
    for j in 1:nm
        GS_tunneling[:,j] = setup.fermion_op[j] * st_initial[:,1]
    end

    # tunnelling amplitudes into each final eigenstate through each orbital,
    # independent of both position and energy
    amplitudes = st_tunneling' * GS_tunneling
    # pole positions on the same axis as the enrg_range of ldos_anisotropic
    poles = -(enrg_tunneling .- enrg_initial[1] .- setup.mu)

    enrg_slices = if energies === nothing
        # enrg_tunneling is sorted ascending, so poles descends: the first
        # entries are the lowest excitations, i.e. the peaks nearest the
        # Fermi level
        selected = sort(poles[1:min(nbr_peaks, length(poles))])
        println("Calculating 2D maps at automatically determined peaks ($(_list_energies(selected)))")
        selected
    else
        println("Calculating 2D maps at energies ($(_list_energies(energies)))")
        energies
    end

    xs = -r_max:dr:r_max
    ys = -r_max:dr:r_max
    radius = sqrt((nm-1)/2)
    r_sphere = pi*radius

    gauss = 1/(width*sqrt(2*pi)) .* exp.(-((poles .- enrg_slices') ./ width).^2 ./ 2)

    ldos = zeros(Float64, length(ys), length(xs), length(enrg_slices))
    # real and imaginary parts kept apart so both contractions stay real (BLAS)
    wf_re = zeros(Float64, nm, length(ys))
    wf_im = zeros(Float64, nm, length(ys))
    nbr_offsphere = 0

    for i in eachindex(xs)
        for j in eachindex(ys)
            r = hypot(xs[i], ys[j])
            if r > r_sphere
                wf_re[:,j] .= 0
                wf_im[:,j] .= 0
                nbr_offsphere += 1
                continue
            end
            theta = r/radius
            phi = atan(ys[j], xs[i]) + phi_offset
            for k in 1:nm
                y_qqm = computeYQQm(nm, nm - k, theta, phi)
                wf_re[k,j] = real(y_qqm)
                wf_im[k,j] = imag(y_qqm)
            end
        end

        overlaps = (amplitudes * wf_re).^2 .+ (amplitudes * wf_im).^2
        ldos[:, i, :] = transpose(overlaps) * gauss

        for j in eachindex(ys)
            if hypot(xs[i], ys[j]) > r_sphere
                ldos[j, i, :] .= NaN
            end
        end
    end

    if nbr_offsphere > 0
        @warn "$(nbr_offsphere) of $(length(xs)*length(ys)) grid points lie beyond the sphere (r > $(r_sphere) l_B) and are set to NaN."
    end

    return xs, ys, ldos
end