using STMTools
using ArgParse

using FuzzifiED
using DelimitedFiles
using LinearAlgebra, SparseArrays


settings = ArgParseSettings()
@add_arg_table! settings begin
    "-n"
        help = "number of electrons in the system"
        arg_type = Int
        required = true
    "-s"
        help = "twice the number of flux quanta in the system"
        required = true
        arg_type = Int
    "--bias"
        help = "type of tunneling: +1/-1 for electron removal/addition"
        arg_type = Int
        required = true
    "--energies"
        help = "energies to map, as a single value or a range start:stop / start:step:stop. if omitted, the peaks nearest the Fermi level are picked automatically (only available at nu=1)"
        default = nothing
    "--nbr-peaks"
        help = "number of peaks to map when --energies is omitted"
        arg_type = Int
        default = 4
    "--impurity-dist"
        help = "distance from sample to impurity"
        arg_type = Float64
        default = nothing
    "--impurity-charge"
        help = "charge of the impurity"
        arg_type = Float64
        default = 1.
    "--gate-dist"
        help = "distance from sample to gate"
        arg_type = Float64
        default = nothing
    "--nbr-gates"
        help = "number of gates in the setup. options: 0/1/2 (equally spaced)"
        arg_type = Int
        default = 0
    "--rpa"
        help = "turn on RPA screening effect"
        action = :store_true
    "--field"
        help = "additional linear field"
        arg_type = Float64
        default = 0.
    "--width"
        help = "experimental resolution (width of the Gaussian applied)"
        arg_type = Float64
        default = 0.01
    "--r-max"
        help = "maximum distance covered by the real-space map"
        arg_type = Float64
        default = 5.5
    "--dr"
        help = "spatial resolution of the real-space map"
        arg_type = Float64
        default = 0.05
    "--phi-offset"
        help = "rigid rotation of the map about the origin"
        arg_type = Float64
        default = 0.
    "--input"
        help = "directory containing the pseudopotential files"
        default = pwd()
    "--output"
        help = "directory for the output file"
        default = pwd()
    "--threads"
        help = "threads used by FuzzifiED"
        arg_type = Int
        default = Threads.nthreads()
end

# parse arguments
args = parse_args(settings)
bias = args["bias"]
ne = args["n"]
nm = args["s"] + 1
impurity_charge = args["impurity-charge"]
d_i = args["impurity-dist"]
d_g = args["gate-dist"]
nbr_g = args["nbr-gates"]
rpa = args["rpa"]
field = args["field"]
width = args["width"]
r_max = args["r-max"]
dr = args["dr"]
phi_offset = args["phi-offset"]
nbr_peaks = args["nbr-peaks"]
energies = (args["energies"] === nothing) ? nothing : parse_float_range(args["energies"])

input_dir = abspath(args["input"])
output_dir = abspath(args["output"])

FuzzifiED.NumThreads=args["threads"]
FuzzifiED.ElementType = Float64

rpa_tag = rpa ? "_rpa" : ""
if  d_i === nothing
    throw(ArgumentError("Impurity needs to be specified in the current code."))
end
if nbr_g > 0 && d_g === nothing
    throw(ArgumentError("Distance to gate needs to be specified in this setup."))
end
screening_tag = (nbr_g == 0) ? "bare" : "screened$(nbr_g)"
if nbr_g > 1
    throw(ArgumentError("Function not implemented for the desired gate setup."))
end


if ne != nm # initial number of anyons assuming we work with Laughlin 1/3
    nbr_qp = (3*ne - 3) - (nm - 1)
    charge_qp = 1//3
else # exception for nu=1
    nbr_qp = 0
    charge_qp = 1//1
end


interaction_pspot = vec(readdlm(joinpath(input_dir, "$(screening_tag)_coulomb_dg_$(fmt(d_g))$(rpa_tag)_disk.dat")))
impurity_pot = vec(readdlm(joinpath(input_dir, "$(screening_tag)_impurity_qi_$(fmt(impurity_charge))_di_$(fmt(d_i))_dg_$(fmt(d_g))$(rpa_tag)_disk.dat")))
println("Retrieved pseudopotentials and impurity one-body potentials.")


xs, ys, ldos = ldos_anisotropic_map2d(
    ne, nm, bias, r_max, dr, energies,
    interaction_pspot, impurity_pot; field=field,
    nbr_qp=nbr_qp, charge_qp=charge_qp,
    width=width, phi_offset=phi_offset, nbr_peaks=nbr_peaks)

# ldos[:, :, s] has rows indexing ys and columns xs, so vec runs over y fastest
x_col = repeat(xs, inner=[length(ys)])
y_col = vec(repeat(ys, outer=[length(xs)]))

for s in axes(ldos, 3)
    # automatically picked peaks are only printed by the function, so index them
    slice_tag = (energies === nothing) ? "peak_$(s)" : "enrg_$(fmt(energies[s]))"
    open(joinpath(output_dir, "ldos_map2d_n_$(ne)_2s_$(nm-1)_bias_$(bias)_qi_$(fmt(impurity_charge))_di_$(fmt(d_i))_dg_$(fmt(d_g))$(rpa_tag)_field_$(fmt(field))_$(slice_tag).txt"); write=true) do f
             write(f, "#x/l_B #y/l_B #LDOS\n")
             writedlm(f, hcat(x_col, y_col, vec(ldos[:, :, s])), ',')
    end
end
