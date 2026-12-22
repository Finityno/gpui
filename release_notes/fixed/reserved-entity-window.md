gpui: Like `new`, `insert_entity` now notifies `observe_new` and associates
the entity with its insertion window. If that window closes before observers
run, they receive `None` instead of panicking. Async window contexts fall
back to app-scoped creation only when the window has closed.
