// These mirror api/schema.py. The new backend has no /schema endpoint, so the lists live here.
export const IONS = ["Li", "Na", "K", "Mg", "Ca", "Zn", "Al", "Y"];
export const CRYSTAL_SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"];
export const SG_RANGES = {
  triclinic: [1, 2], monoclinic: [3, 15], orthorhombic: [16, 74], tetragonal: [75, 142],
  trigonal: [143, 167], hexagonal: [168, 194], cubic: [195, 230],
};
export const MAX_ELEMENTS = 8;
export const ELEMENTS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr " +
  "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu " +
  "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split(" ");

// "MnBO3" -> {Mn:1, B:1, O:3}. Returns null for anything it cannot read safely (brackets etc.).
export function parseFormula(f) {
  if (!f || /[()[\]]/.test(f)) return null;
  const out = {}, re = /([A-Z][a-z]?)(\d*\.?\d*)/g;
  let m, used = 0;
  while ((m = re.exec(f))) { used += m[0].length; out[m[1]] = (out[m[1]] || 0) + (m[2] === "" ? 1 : Number(m[2])); }
  return used === f.length && Object.keys(out).length ? out : null;
}