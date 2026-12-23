gpui: An element that lays out items of its own, such as a virtualized stack,
can draw them again from the last frame while a scroll only moves them. Keep a
`RecordedItems` in its state, lay each item out with `Window::lay_out_item`,
then use `Window::prepaint_item` and `Window::paint_item`. `prepaint_item`
returns `false` when the item has to be built after all, with
`Window::build_item`. Turn it on with `App::set_item_replay(true)` or
`GPUI_ITEM_REPLAY=1`; it needs view retention. A `list` whose rows hold such
items then scrolls by whole device pixels.
