//! The bounded EXL3 cache's idle calls, as methods of metal_gpu.zig's Gpu.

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
