gpui: `degrees`, `gradians`, `radians` and `turns` now construct `Radians`
in constant expressions. Replace `percentage(0.25)` with `turns(0.25)` for a
quarter turn. `percentage` and `Percentage` are deprecated. If you store a
`Percentage`, use `Radians` instead and convert the fraction with `turns`.
