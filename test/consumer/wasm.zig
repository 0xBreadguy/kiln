const core = @import("kiln-core");
const behaviors = @import("kiln-behaviors");

export fn probe(x: f32) f32 {
    var slider = behaviors.SliderState.init(0, 1, 0, 0);
    _ = slider.nudge(x, false);
    var spring: core.motion.Spring = .init(0);
    spring.setTarget(slider.value, false);
    spring.step(1.0 / 60.0, false);
    return spring.value;
}
