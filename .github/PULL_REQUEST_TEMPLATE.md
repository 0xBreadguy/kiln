## Summary

- What changed and why:

## Verification

- [ ] `zig fmt --check build.zig build.zig.zon src tools examples test`
- [ ] `zig build lint -- --stats` (AST lint gate)
- [ ] `zig build test` (Debug & ReleaseFast)
- [ ] `zig build test-headless` (Debug & ReleaseFast)
- [ ] `zig build smoke-core` & `zig build smoke-behaviors`
- [ ] `zig build bench` (if renderer, text, PNG, or readback hot paths changed)

## Checklist

- [ ] No secrets, local paths, or dead files introduced
- [ ] No planning docs, roadmaps, or milestone scratchpads committed
- [ ] `README.md` / `ARCHITECTURE.md` updated if public APIs, CLI flags, or wire contracts changed
