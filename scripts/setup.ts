import { existsSync, lstatSync, mkdirSync, symlinkSync, unlinkSync } from "node:fs"
import { resolve } from "node:path"

const REPO_ROOT = resolve(import.meta.dir, "..")
const VENDOR_DIR = resolve(REPO_ROOT, "vendor")
const TARDIGRADE_REPO = "https://github.com/clavia-labs/tardigrade.git"
const LME_V2_REPO = "https://github.com/xiaowu0162/LongMemEval-V2.git"
const CL_BENCH_REPO = "https://github.com/pgasawa/continual-learning-bench.git"

const args = new Set(process.argv.slice(2))

function run(cmd: string[], cwd = REPO_ROOT) {
  const proc = Bun.spawnSync(cmd, { cwd, stdio: ["inherit", "inherit", "inherit"] })
  if (proc.exitCode !== 0) {
    throw new Error(`Command failed (${proc.exitCode}): ${cmd.join(" ")}`)
  }
}

function linkPath(target: string, dest: string) {
  try {
    lstatSync(dest)
    unlinkSync(dest)
  } catch {}
  symlinkSync(target, dest)
}

mkdirSync(VENDOR_DIR, { recursive: true })

// 1. Resolve Tardigrade checkout (env override, sibling ../tardigrade, or fresh clone)
const envTardigrade = process.env.TARDIGRADE_DIR ? resolve(process.env.TARDIGRADE_DIR) : undefined
const siblingTardigrade = resolve(REPO_ROOT, "../tardigrade")
const vendorTardigrade = resolve(VENDOR_DIR, "tardigrade")

let tardigradeRoot: string
if (envTardigrade && existsSync(envTardigrade)) {
  tardigradeRoot = envTardigrade
  console.log(`Using TARDIGRADE_DIR: ${tardigradeRoot}`)
} else if (existsSync(siblingTardigrade)) {
  tardigradeRoot = siblingTardigrade
  console.log(`Using sibling checkout: ${tardigradeRoot}`)
} else {
  if (!existsSync(vendorTardigrade)) {
    console.log(`Cloning ${TARDIGRADE_REPO} into ${vendorTardigrade}...`)
    run(["git", "clone", "--depth", "1", TARDIGRADE_REPO, vendorTardigrade])
  }
  tardigradeRoot = vendorTardigrade
}

if (!existsSync(resolve(tardigradeRoot, "node_modules"))) {
  console.log(`Installing dependencies in ${tardigradeRoot}...`)
  run(["bun", "install"], tardigradeRoot)
}

// Link vendor/tardigrade and node_modules so @clavia/tardigrade-* workspace packages resolve cleanly
if (tardigradeRoot !== vendorTardigrade) {
  linkPath(tardigradeRoot, vendorTardigrade)
}
linkPath(resolve(tardigradeRoot, "node_modules"), resolve(REPO_ROOT, "node_modules"))
console.log("Linked @clavia/tardigrade-* workspace dependencies.")

// 2. Optionally clone upstream Python harnesses for LongMemEval V2 and CL-Bench
if (args.has("--upstream")) {
  const lmeV2Dir = resolve(VENDOR_DIR, "LongMemEval-V2")
  if (!existsSync(lmeV2Dir)) {
    console.log(`Cloning ${LME_V2_REPO}...`)
    run(["git", "clone", "--depth", "1", LME_V2_REPO, lmeV2Dir])
  }
  const clBenchDir = resolve(VENDOR_DIR, "continual-learning-bench")
  if (!existsSync(clBenchDir)) {
    console.log(`Cloning ${CL_BENCH_REPO}...`)
    run(["git", "clone", "--depth", "1", CL_BENCH_REPO, clBenchDir])
  }
  console.log("Upstream Python harnesses ready in vendor/.")
}

console.log("Setup complete.")
