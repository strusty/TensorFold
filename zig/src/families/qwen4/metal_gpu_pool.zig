//! The bounded expert caches' admission, loading and idle calls; those that take `g` are metal_gpu.zig's methods.
const std = @import("std");
const admission = @import("native_admission.zig");
const cfg = @import("config.zig");
const nvfp4 = @import("metal_nvfp4_pool.zig");
const Reader = @import("reader.zig").Reader;

pub fn suspendExl3Lru(g: anytype) !void {
    if (comptime @FieldType(@TypeOf(g.*), "exl3") == ?void) return;
    const v = if (g.exl3) |*x| x else return;
    if (!v.isStreaming()) return;
    try g.backend.drain();
    try v.suspendCache(g.backend);
}
pub fn resumeExl3Lru(g: anytype) !void {
    if (comptime @FieldType(@TypeOf(g.*), "exl3") == ?void) return;
    const v = if (g.exl3) |*x| x else return;
    if (!v.isStreaming()) return;
    try g.backend.drain();
    try v.resumeCache(g.backend.device, g.backend);
}

/// The pool holds only the checkpoint's own NVFP4 experts, routed once a layer: other experts beside it are refused.
pub fn expertPoolAlone(io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, p: *cfg.Problem) !void {
    if (cascade) return p.reject("expert_cache_bytes: hc_cascade routes outside the NVFP4 expert pool");
    if (other_experts or @import("moe_quant.zig").hasPack(io, dir)) return p.reject("expert_cache_bytes: this folder serves packed experts, which have no byte limit");
}
/// maxInt(u64) takes what the budget leaves, or one pass's experts, so that admission names a short budget.
pub fn expertPoolLimit(c: *const cfg.Config, base: u64, o: admission.Options, embedding: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    if (o.expert_cache_bytes != std.math.maxInt(u64)) return o.expert_cache_bytes;
    const slack = try @import("metal_exl3_lru_layout.zig").budgetSlack(c, .metal, base, o, embedding, p);
    return @max(slack, try nvfp4.least(c, try admission.maxBatchRows(o)));
}
/// Only called with a limit set. A checkpoint the pool serves is refused by name when something beside it would route.
pub fn usesExpertPool(reader: *const Reader, io: std.Io, dir: []const u8, other_experts: bool, cascade: bool, p: *cfg.Problem) !bool {
    if (!nvfp4.matches(reader)) return false;
    try expertPoolAlone(io, dir, other_experts, cascade, p);
    return true;
}
pub fn expertPoolBytes(c: *const cfg.Config, rows: usize, limit: u64, p: *cfg.Problem) !usize {
    return nvfp4.bytes(c, rows, limit, p);
}
pub fn loadExpertPool(g: anytype, a: std.mem.Allocator, reader: *Reader, rows: usize, limit: u64, p: *cfg.Problem) !void {
    const Pool = @typeInfo(@FieldType(@TypeOf(g.*), "nvfp4_pool")).optional.child;
    g.nvfp4_pool = if (Pool == void) return error.Qwen4RoutedLayer else try Pool.load(a, reader, g, rows, limit, p);
}
