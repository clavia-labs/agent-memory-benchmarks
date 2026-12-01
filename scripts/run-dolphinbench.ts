import { existsSync } from "node:fs"
import { resolve } from "node:path"

const [script, ...rest] = process.argv.slice(2)
if (!script) {
  console.error("Usage: bun run scripts/run-dolphinbench.ts <script> [...args]")
  process.exit(1)
}

const dolphinDir = resolve(process.env.DOLPHINBENCH_DIR ?? "datasets/dolphinbench")
const venvPython = resolve(dolphinDir, ".venv/bin/python")
const python = process.env.PYTHON ?? (existsSync(venvPython) ? venvPython : "python3")

const proc = Bun.spawnSync([python, script, ...rest], {
  stdio: ["inherit", "inherit", "inherit"],
  env: { ...process.env, DOLPHINBENCH_DIR: dolphinDir },
})
process.exit(proc.exitCode ?? 1)
