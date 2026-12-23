gpui_platform_macos: A window that is drawn again because its content changed
draws only the parts that differ from an earlier frame it can still build on,
and the parts where something loops or fades, such as a spinner or an arriving
word. Set `GPUI_REBUILT_DAMAGE=0` to draw such frames whole; frames that only
advance an animation are not affected.
