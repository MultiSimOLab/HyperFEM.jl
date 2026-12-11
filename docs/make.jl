using Documenter
using HyperFEM

readme_path = joinpath(@__DIR__, "..", "README.md")
index_path = joinpath(@__DIR__, "src", "index.md")

readme_content = read(readme_path, String)
header_start = findfirst("# Multiphysics", readme_content)
readme_content = header_start !== nothing ? readme_content[header_start.start:end] : readme_content
readme_content = replace(readme_content, "docs/src/assets/" => "assets/")  # README paths are relative to the repo root
# links of the README to pages of this documentation become relative links (checked by Documenter, not by linkcheck)
readme_content = replace(readme_content, r"https://multisimolab\.github\.io/HyperFEM\.jl/dev/(\w+)/" => s"\1.md")
readme_content = replace(readme_content, r"(<p align=\"center\"><img.*?</p>)" => s"```@raw html\n\1\n```")
write(index_path, readme_content)

# Tutorials page: the intro in tutorials_intro.md plus two lists generated from the tutorials repository: the short
# tutorials, tutorials/<name>.jl, in the order of `SHORT_TUTORIALS` (src/HyperFEMTutorials.jl of that repository),
# and the validation examples, validation/E<NN>_<Name>.jl (src/ in older versions of the repository). The link
# text and the summary come from the script's Literate header:
#   # # Title
#   #
#   # Summary (the first paragraph)
# Without a header, the file name is the link text and the summary is an empty string. Each title links to the
# page rendered by the tutorials' own documentation, and "source" to the script at the commit that was listed.
const TUTORIALS_REPO = "https://github.com/MultiSimOLab/HyperFEMTutorials"
const TUTORIALS_SITE = "https://multisimolab.github.io/HyperFEMTutorials/dev"

function tutorial_header(path)
  lines = readlines(path)
  start = findfirst(!isempty ∘ strip, lines)
  start === nothing && return ("", "")
  m = match(r"^#\s*#\s+(.+?)\s*$", lines[start])
  m === nothing && return ("", "")
  summary = String[]
  for line in lines[start+1:end]
    s = match(r"^#\s?(.*?)\s*$", line)
    isempty(summary) && s !== nothing && isempty(s[1]) && continue   # blank comment lines before the summary
    (s === nothing || isempty(s[1]) || startswith(s[1], "#")) && break
    push!(summary, s[1])
  end
  return (String(m[1]), join(summary, " "))
end

function list_entry(io, repo_dir, sha, folder, file)
  title, summary = tutorial_header(joinpath(repo_dir, folder, file))
  name = splitext(file)[1]
  print(io, "* [", isempty(title) ? file : title, "](", TUTORIALS_SITE, "/tutorials/", name, "/)")
  print(io, " ([source](", TUTORIALS_REPO, "/blob/", sha, "/", folder, "/", file, "))")
  println(io, isempty(summary) ? "" : ": " * summary)
end

# the files of the short tutorials in the order of SHORT_TUTORIALS (none in older versions of the repository)
function short_tutorials(repo_dir)
  isdir(joinpath(repo_dir, "tutorials")) || return String[]
  m = Module()
  Base.include(m, joinpath(repo_dir, "src", "HyperFEMTutorials.jl"))
  files = Base.invokelatest(m) do m                 # bindings defined by the include: read in the newest world
    mod = getfield(m, :HyperFEMTutorials)
    isdefined(mod, :SHORT_TUTORIALS) ? [t.file for t in mod.SHORT_TUTORIALS] : nothing
  end
  files === nothing ? sort(filter(endswith(".jl"), readdir(joinpath(repo_dir, "tutorials")))) : files
end

function tutorials_list(repo_dir, sha)
  io = IOBuffer()
  short = short_tutorials(repo_dir)
  if !isempty(short)
    println(io, "### Tutorials\n\nShort scripts to learn HyperFEM, in order: the problem, the theory it needs and a simple implementation.\n")
    foreach(f -> list_entry(io, repo_dir, sha, "tutorials", f), short)
    println(io, "\n### Validation examples\n\nLarger problems solved in full, with quantitative checks of their results.\n")
  end
  folder = isdir(joinpath(repo_dir, "validation")) ? "validation" : "src"
  for file in sort(filter(f -> occursin(r"^E\d+_.*\.jl$", f), readdir(joinpath(repo_dir, folder))))
    list_entry(io, repo_dir, sha, folder, file)
  end
  return String(take!(io))
end

function write_tutorials_page(page_path)
  intro = read(joinpath(@__DIR__, "tutorials_intro.md"), String)
  list = mktempdir() do dir
    try
      run(pipeline(`git clone --quiet --depth 1 $TUTORIALS_REPO $dir`; stderr = devnull))
      tutorials_list(dir, readchomp(`git -C $dir rev-parse HEAD`))
    catch e
      @warn "Could not fetch the tutorials repository; the tutorials page will only link to it." exception = e
      "See the [tutorials documentation]($TUTORIALS_SITE/).
"
    end
  end
  write(page_path, rstrip(intro) * "

" * list)
end

write_tutorials_page(joinpath(@__DIR__, "src", "tutorials.md"))

makedocs(
  sitename = "HyperFEM.jl",
  modules = [
    HyperFEM,
    HyperFEM.TensorAlgebra,
    HyperFEM.PhysicalModels,
    HyperFEM.WeakForms,
    HyperFEM.Solvers,
    HyperFEM.DiscreteModeling,
    HyperFEM.DiscreteModeling.EvolutionFunctions,
    HyperFEM.DiscreteModeling.CartesianTags,
    HyperFEM.ComputationalModels
  ],
  pages = [
    "Home" => "index.md",           # Inject README.md (previously cloned into index.md)
    "Tutorials" => "tutorials.md",  # Generated from the tutorials repository
    "Load stepping and solvers" => "solvers.md",
    "Staggered models" => "staggered.md",
    "Time integration" => "transient.md",
    "Harmonic problems" => "harmonic.md",
    "Output" => "output.md",
    "Tensor algebra" => "tensor_algebra.md",
    "API reference" => "api.md"     # Inject the docstrings from the code
  ],
  format = Documenter.HTML(
    prettyurls = get(ENV, "CI", "false") == "true",
    canonical = "https://MultiSimOLab.github.io/HyperFEM.jl",
    size_threshold = 400 * 2^10,        # the API reference is one page with every docstring (~210 KiB)
    size_threshold_warn = 250 * 2^10,
  ),
  checkdocs = :none,
  warnonly = false,
  linkcheck = get(ENV, "CI", "false") == "true", # check links only if running in ci
  linkcheck_ignore = [r"^mailto:"],
)

deploydocs(
  repo = "github.com/MultiSimOLab/HyperFEM.jl.git",
  devbranch = "main"
)
