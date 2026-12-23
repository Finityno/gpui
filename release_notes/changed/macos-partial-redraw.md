gpui_platform_macos: A window that is drawn again because its content changed
draws only the parts that differ from an earlier frame it can still build on.
Frames in which something loops or fades are still drawn whole. Set
`GPUI_REBUILT_DAMAGE=0` to draw every such frame whole; frames that only
advance an animation are not affected.
