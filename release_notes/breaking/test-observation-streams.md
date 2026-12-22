gpui: `TestAppContext::notifications` and `events` now return
`gpui::Observation<T>` and unsubscribe when dropped. Cancelling
`TestAppContext::condition` also removes its observer. [Update event stream
consumers](#migration) if they depend on the channel receiver type.

## Use observation streams in tests

Replace explicit `futures::channel::mpsc::UnboundedReceiver<Evt>` types for
`cx.events(&entity)` with `gpui::Observation<Evt>`. Import `futures::StreamExt`
and use `events.next().await` to read events. Both streams now hold a local
subscription and are not `Send`. Poll them on the foreground executor and
forward individual items if you need them on another thread. When the entity
or app goes away, buffered items remain readable before the stream ends.
