import { existsSync, lstatSync, mkdirSync, symlinkSync, unlinkSync } from "node:fs"
import { resolve } from "node:path"

const REPO_ROOT = resolve(import.meta.dir, "..")
const VENDOR_DIR = resolve(REPO_ROOT, "vendor")

export const PINNED_REPOS = {
  tardigrade: {
    url: "https://github.com/clavia-labs/tardigrade.git",
    commit: "593ca911a6e5f136e07e0fd1237e6898dcbfd7d2",
  },
  longmemevalV2: {
    url: "https://github.com/xiaowu0162/LongMemEval-V2.git",
    commit: "2cc8c540bdb87fe6761629b585e727e1c4704520",
  },
  continualLearningBench: {
    url: "https://github.com/pgasawa/continual-learning-bench.git",
    commit: "5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26",
  },
} as const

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

function clonePinned(url: string, commit: string, dest: string) {
  if (existsSync(dest)) return
  mkdirSync(dest, { recursive: true })
  run(["git", "init", "-q"], dest)
  run(["git", "remote", "add", "origin", url], dest)
  run(["git", "fetch", "--depth", "1", "origin", commit], dest)
  run(["git", "checkout", "-q", "FETCH_HEAD"], dest)
}

mkdirSync(VENDOR_DIR, { recursive: true })

// 1. Resolve Tardigrade checkout (env override, sibling ../tardigrade unless --fresh, or pinned clone)
const envTardigrade = process.env.TARDIGRADE_DIR ? resolve(process.env.TARDIGRADE_DIR) : undefined
const siblingTardigrade = resolve(REPO_ROOT, "../tardigrade")
const vendorTardigrade = resolve(VENDOR_DIR, "tardigrade")

let tardigradeRoot: string
if (envTardigrade && existsSync(envTardigrade)) {
  tardigradeRoot = envTardigrade
  console.log(`Using TARDIGRADE_DIR: ${tardigradeRoot}`)
} else if (!args.has("--fresh") && existsSync(siblingTardigrade)) {
  tardigradeRoot = siblingTardigrade
  console.log(`Using sibling checkout: ${tardigradeRoot}`)
} else {
  console.log(`Cloning tardigrade@${PINNED_REPOS.tardigrade.commit.slice(0, 8)} into ${vendorTardigrade}...`)
  clonePinned(PINNED_REPOS.tardigrade.url, PINNED_REPOS.tardigrade.commit, vendorTardigrade)
  tardigradeRoot = vendorTardigrade
}

if (!existsSync(resolve(tardigradeRoot, "node_modules"))) {
  console.log(`Installing dependencies in ${tardigradeRoot}...`)
  run(["bun", "install"], tardigradeRoot)
}

if (tardigradeRoot !== vendorTardigrade) {
  linkPath(tardigradeRoot, vendorTardigrade)
}
linkPath(resolve(tardigradeRoot, "node_modules"), resolve(REPO_ROOT, "node_modules"))
console.log("Linked @clavia/tardigrade-* workspace dependencies.")

// 2. Optionally clone pinned upstream Python harnesses and wire symlinks
if (args.has("--upstream")) {
  const lmeV2Dir = resolve(VENDOR_DIR, "LongMemEval-V2")
  console.log(`Ensuring LongMemEval-V2@${PINNED_REPOS.longmemevalV2.commit.slice(0, 8)}...`)
  clonePinned(PINNED_REPOS.longmemevalV2.url, PINNED_REPOS.longmemevalV2.commit, lmeV2Dir)

  const clBenchDir = resolve(VENDOR_DIR, "continual-learning-bench")
  console.log(`Ensuring continual-learning-bench@${PINNED_REPOS.continualLearningBench.commit.slice(0, 8)}...`)
  clonePinned(PINNED_REPOS.continualLearningBench.url, PINNED_REPOS.continualLearningBench.commit, clBenchDir)

  const clbSystemDest = resolve(clBenchDir, "src/systems/tardigrade_sessions")
  linkPath(resolve(REPO_ROOT, "benchmarks/cl-bench/tardigrade_sessions"), clbSystemDest)
  console.log(`Linked CL-Bench system -> ${clbSystemDest}`)
}

console.log("Setup complete.")
