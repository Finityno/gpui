//! KeyDispatch is where GPUI deals with binding actions to key events.
//!
//! The key pieces to making a key binding work are to define an action,
//! implement a method that takes that action as a type parameter,
//! and then to register the action during render on a focused node
//! with a keymap context:
//!
//! ```ignore
//! actions!(editor,[Undo, Redo]);
//!
//! impl Editor {
//!   fn undo(&mut self, _: &Undo, _window: &mut Window, _cx: &mut Context<Self>) { ... }
//!   fn redo(&mut self, _: &Redo, _window: &mut Window, _cx: &mut Context<Self>) { ... }
//! }
//!
//! impl Render for Editor {
//!   fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
//!     div()
//!       .track_focus(&self.focus_handle(cx))
//!       .key_context("Editor")
//!       .on_action(cx.listener(Editor::undo))
//!       .on_action(cx.listener(Editor::redo))
//!     ...
//!    }
//! }
//!```
//!
//! Register the keybindings separately with `cx.bind_keys()`.
//!
//! ```ignore
//! cx.bind_keys([
//!   KeyBinding::new("cmd-z", Editor::undo, Some("Editor")),
//!   KeyBinding::new("cmd-shift-z", Editor::redo, Some("Editor")),
//! ])
//! ```
//!
//! With all of this in place, GPUI will ensure that if you have an Editor that contains
//! the focus, hitting cmd-z will Undo.
//!
//! In real apps, it is a little more complicated than this, because typically you have
//! several nested views that each register keyboard handlers. In this case action matching
//! bubbles up from the bottom. For example, if a workspace contains a pane with a focused
//! editor, the editor's bindings take precedence over the pane's, then the workspace's.
//!
//! In GPUI, keybindings are not limited to just single keystrokes, you can define
//! sequences by separating the keys with a space:
//!
//!  KeyBinding::new("cmd-k left", pane::SplitLeft, Some("Pane"))

use crate::{
    Action, ActionRegistry, App, DispatchPhase, EntityId, FocusId, KeyBinding, KeyContext, Keymap,
    Keystroke, ModifiersChangedEvent, Window, util::CapacityShrink,
};
use gpui_util::collections::FxHashMap;
use smallvec::SmallVec;
use std::{
    any::{Any, TypeId},
    cell::RefCell,
    collections::hash_map::Entry,
    mem,
    ops::Range,
    rc::Rc,
};

/// ID of a node within `DispatchTree`. Note that these are **not** stable between frames, and so a
/// `DispatchNodeId` should only be used with the `DispatchTree` that provided it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct DispatchNodeId(pub(crate) usize);

pub(crate) struct DispatchTree {
    node_stack: Vec<DispatchNodeId>,
    pub(crate) context_stack: Vec<KeyContext>,
    view_stack: Vec<EntityId>,
    nodes: Vec<DispatchNode>,
    /// How many nodes there were as each deferred draw began to prepaint.
    deferred_starts: Vec<usize>,
    focusable_node_ids: FxHashMap<FocusId, DispatchNodeId>,
    /// The latest node of each view.
    view_node_ids: FxHashMap<EntityId, DispatchNodeId>,
    /// The earlier nodes of views mounted more than once in the frame, oldest
    /// first. Nearly always empty.
    shared_view_nodes: Vec<(EntityId, DispatchNodeId)>,
    keymap: Rc<RefCell<Keymap>>,
    action_registry: Rc<ActionRegistry>,
    /// Trackers for `nodes`, `focusable_node_ids` and `view_node_ids`; the
    /// three stacks are bounded by tree depth and are not worth tracking.
    shrink: [CapacityShrink; 3],
}

#[derive(Default)]
pub(crate) struct DispatchNode {
    pub(crate) key_listeners: Vec<KeyListener>,
    pub(crate) action_listeners: Vec<DispatchActionListener>,
    pub(crate) modifiers_changed_listeners: Vec<ModifiersChangedListener>,
    pub(crate) context: Option<KeyContext>,
    focus_id: Option<FocusId>,
    view_id: Option<EntityId>,
    parent: Option<DispatchNodeId>,
}

pub(crate) struct ReusedSubtree {
    old_range: Range<usize>,
    new_range: Range<usize>,
    contains_focus: bool,
}

impl ReusedSubtree {
    pub(crate) fn refresh_node_id(&self, node_id: DispatchNodeId) -> DispatchNodeId {
        debug_assert!(
            self.old_range.contains(&node_id.0),
            "node {} was not part of the reused subtree {:?}",
            node_id.0,
            self.old_range
        );
        DispatchNodeId((node_id.0 - self.old_range.start) + self.new_range.start)
    }

    pub(crate) fn contains_focus(&self) -> bool {
        self.contains_focus
    }
}

#[derive(Default, Debug)]
pub(crate) struct Replay {
    pub(crate) keystroke: Keystroke,
    pub(crate) bindings: SmallVec<[KeyBinding; 1]>,
}

#[derive(Default, Debug)]
pub(crate) struct DispatchResult {
    pub(crate) pending: SmallVec<[Keystroke; 1]>,
    pub(crate) pending_has_binding: bool,
    pub(crate) bindings: SmallVec<[KeyBinding; 1]>,
    pub(crate) to_replay: SmallVec<[Replay; 1]>,
    pub(crate) context_stack: Vec<KeyContext>,
}

type KeyListener = Rc<dyn Fn(&dyn Any, DispatchPhase, &mut Window, &mut App)>;
type ModifiersChangedListener = Rc<dyn Fn(&ModifiersChangedEvent, &mut Window, &mut App)>;

#[derive(Clone)]
pub(crate) struct DispatchActionListener {
    pub(crate) action_type: TypeId,
    pub(crate) listener: Rc<dyn Fn(&dyn Any, DispatchPhase, &mut Window, &mut App)>,
}

/// Structural identity for cross-window comparisons. Raw focus and view IDs
/// belong to a particular window, not to the generated UI.
#[cfg(test)]
#[derive(Debug, PartialEq)]
pub(crate) struct DispatchSnapshot {
    parent: Option<usize>,
    view: bool,
    focusable: bool,
    context: Option<KeyContext>,
    keys: usize,
    modifiers: usize,
    actions: SmallVec<[TypeId; 1]>,
}

impl DispatchTree {
    /// A hash of what decides which actions are available and bound where.
    ///
    /// Every question a view can ask about actions (what is available or
    /// bound where the window is focused, or where a focus handle is, the
    /// context stack, whether one focus handle contains another) walks the
    /// path from the root to a focusable node, or to the root when nothing
    /// is focused. So only those paths count: per focusable node, the key
    /// contexts, focus ids and handled actions of it and every node above
    /// it. Nodes no focusable node hangs off (the rows of a list scrolling,
    /// a label appearing) change nothing a view could have asked.
    pub(crate) fn action_fingerprint(&self) -> u64 {
        use std::hash::{Hash as _, Hasher as _};
        if self.nodes.is_empty() {
            return 0;
        }
        let mut paths = FxHashMap::default();
        let mut fingerprint = self.dispatch_path_hash(0, &mut paths);
        for (focus_id, node_id) in &self.focusable_node_ids {
            let mut hasher = gpui_util::collections::FxHasher::default();
            focus_id.hash(&mut hasher);
            self.dispatch_path_hash(node_id.0, &mut paths)
                .hash(&mut hasher);
            // Summed, since the focusable nodes come in no particular order.
            fingerprint = fingerprint.wrapping_add(hasher.finish());
        }
        fingerprint
    }

    /// A hash of the path from the root to `node`, of each node's key
    /// context, focus id and handled actions, remembering in `paths` the
    /// hash of every node it passes.
    fn dispatch_path_hash(&self, node: usize, paths: &mut FxHashMap<usize, u64>) -> u64 {
        use std::hash::{Hash as _, Hasher as _};
        let mut unhashed: SmallVec<[usize; 32]> = SmallVec::new();
        let mut hash = 0;
        let mut current = Some(node);
        while let Some(index) = current {
            if let Some(&known) = paths.get(&index) {
                hash = known;
                break;
            }
            unhashed.push(index);
            current = self
                .nodes
                .get(index)
                .and_then(|node| node.parent)
                .map(|parent| parent.0);
        }
        for &index in unhashed.iter().rev() {
            let Some(node) = self.nodes.get(index) else {
                continue;
            };
            let mut hasher = gpui_util::collections::FxHasher::default();
            hash.hash(&mut hasher);
            node.context.hash(&mut hasher);
            node.focus_id.hash(&mut hasher);
            for listener in &node.action_listeners {
                listener.action_type.hash(&mut hasher);
            }
            hash = hasher.finish();
            paths.insert(index, hash);
        }
        hash
    }


    #[cfg(test)]
    pub(crate) fn snapshot(&self) -> Vec<DispatchSnapshot> {
        for (&id, &node) in &self.focusable_node_ids {
            assert_eq!(self.node(node).focus_id, Some(id), "stale focus lookup");
        }
        for (&id, &node) in &self.view_node_ids {
            assert_eq!(self.node(node).view_id, Some(id), "stale view lookup");
        }
        for &(id, node) in &self.shared_view_nodes {
            assert_eq!(self.node(node).view_id, Some(id), "stale shared view");
        }
        self.nodes
            .iter()
            .enumerate()
            .map(|(ix, node)| {
                if let Some(id) = node.focus_id {
                    assert!(
                        self.focusable_node_ids.contains_key(&id),
                        "missing focus at {ix}"
                    );
                }
                if let Some(id) = node.view_id {
                    assert!(
                        self.view_nodes(id).any(|node| node.0 == ix),
                        "missing view at {ix}"
                    );
                }
                assert!(
                    node.parent.is_none_or(|parent| parent.0 < ix),
                    "invalid dispatch parent at {ix}"
                );
                DispatchSnapshot {
                    parent: node.parent.map(|parent| parent.0),
                    view: node.view_id.is_some(),
                    focusable: node.focus_id.is_some(),
                    context: node.context.clone(),
                    keys: node.key_listeners.len(),
                    modifiers: node.modifiers_changed_listeners.len(),
                    actions: node
                        .action_listeners
                        .iter()
                        .map(|listener| listener.action_type)
                        .collect(),
                }
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn focus_index(&self, id: FocusId) -> Option<usize> {
        self.focusable_node_id(id).map(|node| node.0)
    }

    pub(crate) fn new(keymap: Rc<RefCell<Keymap>>, action_registry: Rc<ActionRegistry>) -> Self {
        Self {
            node_stack: Vec::new(),
            context_stack: Vec::new(),
            view_stack: Vec::new(),
            nodes: Vec::new(),
            deferred_starts: Vec::new(),
            focusable_node_ids: FxHashMap::default(),
            view_node_ids: FxHashMap::default(),
            shared_view_nodes: Vec::new(),
            keymap,
            action_registry,
            shrink: Default::default(),
        }
    }

    pub(crate) fn clear(&mut self) {
        self.node_stack.clear();
        self.context_stack.clear();
        self.view_stack.clear();
        self.deferred_starts.clear();
        self.shared_view_nodes.clear();
        let [nodes, focusable_node_ids, view_node_ids] = &mut self.shrink;
        nodes.clear_vec(&mut self.nodes);
        focusable_node_ids.clear_map(&mut self.focusable_node_ids);
        view_node_ids.clear_map(&mut self.view_node_ids);
    }

    /// Shrinks this tree's storage to twice the fill of `rendered`, the tree
    /// still dispatching events, once the window has stopped drawing; see
    /// [`CapacityShrink::idle_target`]. With `None` this is the tree
    /// dispatching events, and keeps twice its own fill with its nodes as
    /// they are.
    pub(crate) fn shrink_idle(&mut self, rendered: Option<&DispatchTree>) {
        let fill = |tree: &DispatchTree| {
            [
                tree.nodes.len(),
                tree.focusable_node_ids.len(),
                tree.view_node_ids.len(),
            ]
        };
        let [nodes_len, focusable_node_ids_len, view_node_ids_len] =
            fill(rendered.unwrap_or(&*self));
        let [nodes, focusable_node_ids, view_node_ids] = &mut self.shrink;
        nodes.shrink_vec_idle(&mut self.nodes, nodes_len);
        focusable_node_ids.shrink_map_idle(&mut self.focusable_node_ids, focusable_node_ids_len);
        view_node_ids.shrink_map_idle(&mut self.view_node_ids, view_node_ids_len);
        self.shared_view_nodes
            .shrink_to(self.shared_view_nodes.len() * 2);
    }

    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn push_node(&mut self) -> DispatchNodeId {
        let parent = self.node_stack.last().copied();
        let node_id = DispatchNodeId(self.nodes.len());

        self.nodes.push(DispatchNode {
            parent,
            ..Default::default()
        });
        self.node_stack.push(node_id);
        node_id
    }

    pub(crate) fn set_active_node(&mut self, node_id: DispatchNodeId) {
        let next_node_parent = self.nodes[node_id.0].parent;
        while self.node_stack.last().copied() != next_node_parent && !self.node_stack.is_empty() {
            self.pop_node();
        }

        if self.node_stack.last().copied() == next_node_parent {
            self.node_stack.push(node_id);
            let active_node = &self.nodes[node_id.0];
            if let Some(view_id) = active_node.view_id {
                self.view_stack.push(view_id)
            }
            if let Some(context) = active_node.context.clone() {
                self.context_stack.push(context);
            }
        } else {
            debug_assert_eq!(self.node_stack.len(), 0);

            let mut current_node_id = Some(node_id);
            while let Some(node_id) = current_node_id {
                let node = &self.nodes[node_id.0];
                if let Some(context) = node.context.clone() {
                    self.context_stack.push(context);
                }
                if let Some(view_id) = node.view_id {
                    self.view_stack.push(view_id);
                }
                self.node_stack.push(node_id);
                current_node_id = node.parent;
            }

            self.context_stack.reverse();
            self.view_stack.reverse();
            self.node_stack.reverse();
        }
    }

    pub(crate) fn set_key_context(&mut self, context: KeyContext) {
        self.active_node().context = Some(context.clone());
        self.context_stack.push(context);
    }

    pub(crate) fn set_focus_id(&mut self, focus_id: FocusId) {
        let node_id = *self.node_stack.last().unwrap();
        self.nodes[node_id.0].focus_id = Some(focus_id);
        self.focusable_node_ids.insert(focus_id, node_id);
    }

    pub(crate) fn set_view_id(&mut self, view_id: EntityId) {
        if self.view_stack.last().copied() != Some(view_id) {
            let node_id = *self.node_stack.last().unwrap();
            self.nodes[node_id.0].view_id = Some(view_id);
            if let Some(earlier) = self.view_node_ids.insert(view_id, node_id)
                && earlier != node_id
            {
                self.shared_view_nodes.push((view_id, earlier));
            }
            self.view_stack.push(view_id);
        }
    }

    pub(crate) fn pop_node(&mut self) {
        let node = &self.nodes[self.active_node_id().unwrap().0];
        if node.context.is_some() {
            self.context_stack.pop();
        }
        if node.view_id.is_some() {
            self.view_stack.pop();
        }
        self.node_stack.pop();
    }

    fn move_node(&mut self, source: &mut DispatchNode) {
        self.push_node();
        if let Some(context) = source.context.clone() {
            self.set_key_context(context);
        }
        if let Some(focus_id) = source.focus_id {
            self.set_focus_id(focus_id);
        }
        if let Some(view_id) = source.view_id {
            self.set_view_id(view_id);
        }

        let target = self.active_node();
        target.key_listeners = mem::take(&mut source.key_listeners);
        target.action_listeners = mem::take(&mut source.action_listeners);
        target.modifiers_changed_listeners = mem::take(&mut source.modifiers_changed_listeners);
    }

    /// Makes `parent` the active node for a deferred draw to prepaint inside.
    pub(crate) fn begin_deferred_draw(&mut self, parent: DispatchNodeId) {
        self.set_active_node(parent);
        self.deferred_starts.push(self.nodes.len());
    }

    /// Clears what painting would have set on the nodes inside the active one,
    /// whose element does not paint its children. Nodes reused in prepaint
    /// bring the last frame's.
    pub(crate) fn clear_paint_state_inside_active_node(&mut self) {
        let Some(active) = self.active_node_id() else {
            return;
        };
        // A deferred draw paints whatever its ancestors do.
        let next_deferred = self.deferred_starts.partition_point(|&start| start <= active.0);
        let end = self
            .deferred_starts
            .get(next_deferred)
            .map_or(self.nodes.len(), |&start| start);
        for node in &mut self.nodes[active.0 + 1..end] {
            if node.parent.is_none_or(|parent| parent.0 < active.0) {
                break;
            }
            node.context = None;
            node.key_listeners.clear();
            node.action_listeners.clear();
            node.modifiers_changed_listeners.clear();
        }
    }

    pub(crate) fn reuse_subtree(
        &mut self,
        old_range: Range<usize>,
        source: &mut Self,
        focus: Option<FocusId>,
    ) -> ReusedSubtree {
        let new_range = self.nodes.len()..self.nodes.len() + old_range.len();

        let mut contains_focus = false;
        let mut source_stack = vec![];
        for (source_node_id, source_node) in source
            .nodes
            .iter_mut()
            .enumerate()
            .skip(old_range.start)
            .take(old_range.len())
        {
            let source_node_id = DispatchNodeId(source_node_id);
            while let Some(source_ancestor) = source_stack.last() {
                if source_node.parent == Some(*source_ancestor) {
                    break;
                } else {
                    source_stack.pop();
                    self.pop_node();
                }
            }

            source_stack.push(source_node_id);
            if source_node.focus_id.is_some() && source_node.focus_id == focus {
                contains_focus = true;
            }
            self.move_node(source_node);
        }

        while !source_stack.is_empty() {
            source_stack.pop();
            self.pop_node();
        }

        ReusedSubtree {
            old_range,
            new_range,
            contains_focus,
        }
    }

    /// Copies the nodes `range` of `source` as [`Self::reuse_subtree`] does,
    /// as one stretch of several: `open` holds, innermost last, the nodes of
    /// `source` the copy is inside of, which stay open after it for what
    /// follows to hang off. Returns whether a node copied holds `focus`.
    pub(crate) fn copy_stretch(
        &mut self,
        range: Range<usize>,
        source: &Self,
        open: &mut Vec<DispatchNodeId>,
        focus: Option<FocusId>,
    ) -> bool {
        let mut contains_focus = false;
        for (source_node_id, source_node) in source
            .nodes
            .iter()
            .enumerate()
            .skip(range.start)
            .take(range.len())
        {
            while let Some(&ancestor) = open.last() {
                if source_node.parent == Some(ancestor) {
                    break;
                }
                open.pop();
                self.pop_node();
            }
            open.push(DispatchNodeId(source_node_id));
            if source_node.focus_id.is_some() && source_node.focus_id == focus {
                contains_focus = true;
            }
            self.copy_node(source_node);
        }
        contains_focus
    }

    /// Pushes a copy of `source`, leaving it as it was: a stretch copied for
    /// a splice that is rolled back must not have emptied the frame it was
    /// copied from, which the rest of the frame still reads.
    fn copy_node(&mut self, source: &DispatchNode) {
        self.push_node();
        if let Some(context) = source.context.clone() {
            self.set_key_context(context);
        }
        if let Some(focus_id) = source.focus_id {
            self.set_focus_id(focus_id);
        }
        if let Some(view_id) = source.view_id {
            self.set_view_id(view_id);
        }
        let target = self.active_node();
        target.key_listeners = source.key_listeners.clone();
        target.action_listeners = source.action_listeners.clone();
        target.modifiers_changed_listeners = source.modifiers_changed_listeners.clone();
    }

    /// Closes the nodes [`Self::copy_stretch`] left open until the innermost
    /// is `node`, or none is.
    pub(crate) fn close_copied_to(
        &mut self,
        open: &mut Vec<DispatchNodeId>,
        node: Option<DispatchNodeId>,
    ) {
        while let Some(&innermost) = open.last() {
            if Some(innermost) == node {
                break;
            }
            open.pop();
            self.pop_node();
        }
    }

    pub(crate) fn truncate(&mut self, index: usize) {
        for node in &self.nodes[index..] {
            if let Some(focus_id) = node.focus_id {
                self.focusable_node_ids.remove(&focus_id);
            }

            if let Some(view_id) = node.view_id {
                self.view_node_ids.remove(&view_id);
            }
        }
        // A view also mounted before `index` goes back to its latest node there.
        self.shared_view_nodes.retain(|&(_, node)| node.0 < index);
        let mut ix = self.shared_view_nodes.len();
        while ix > 0 {
            ix -= 1;
            let (view_id, node) = self.shared_view_nodes[ix];
            if let Entry::Vacant(entry) = self.view_node_ids.entry(view_id) {
                entry.insert(node);
                self.shared_view_nodes.remove(ix);
            }
        }
        self.nodes.truncate(index);
    }

    pub(crate) fn on_key_event(&mut self, listener: KeyListener) {
        self.active_node().key_listeners.push(listener);
    }

    pub(crate) fn on_modifiers_changed(&mut self, listener: ModifiersChangedListener) {
        self.active_node()
            .modifiers_changed_listeners
            .push(listener);
    }

    pub(crate) fn on_action(
        &mut self,
        action_type: TypeId,
        listener: Rc<dyn Fn(&dyn Any, DispatchPhase, &mut Window, &mut App)>,
    ) {
        self.active_node()
            .action_listeners
            .push(DispatchActionListener {
                action_type,
                listener,
            });
    }

    pub(crate) fn focus_contains(&self, parent: FocusId, child: FocusId) -> bool {
        if parent == child {
            return true;
        }

        if let Some(parent_node_id) = self.focusable_node_ids.get(&parent) {
            let mut current_node_id = self.focusable_node_ids.get(&child).copied();
            while let Some(node_id) = current_node_id {
                if node_id == *parent_node_id {
                    return true;
                }
                current_node_id = self.nodes[node_id.0].parent;
            }
        }
        false
    }

    pub(crate) fn available_actions(&self, target: Option<DispatchNodeId>) -> Vec<Box<dyn Action>> {
        let mut actions = Vec::<Box<dyn Action>>::new();
        for node_id in self.dispatch_path(target) {
            let node = &self.nodes[node_id.0];
            for DispatchActionListener { action_type, .. } in &node.action_listeners {
                if let Err(ix) = actions.binary_search_by_key(action_type, |a| a.as_any().type_id())
                {
                    // Intentionally silence these errors without logging.
                    // If an action cannot be built by default, it's not available.
                    let action = self.action_registry.build_action_type(action_type).ok();
                    if let Some(action) = action {
                        actions.insert(ix, action);
                    }
                }
            }
        }
        actions
    }

    pub(crate) fn is_action_available(
        &self,
        action: &dyn Action,
        target: Option<DispatchNodeId>,
    ) -> bool {
        for node_id in self.dispatch_path(target) {
            let node = &self.nodes[node_id.0];
            if node
                .action_listeners
                .iter()
                .any(|listener| listener.action_type == action.as_any().type_id())
            {
                return true;
            }
        }
        false
    }

    /// Returns key bindings that invoke an action on the currently focused element. Bindings are
    /// returned in the order they were added. For display, the last binding should take precedence.
    ///
    /// Bindings are only included if they are the highest precedence match for their keystrokes, so
    /// shadowed bindings are not included.
    pub(crate) fn bindings_for_action(
        &self,
        action: &dyn Action,
        context_stack: &[KeyContext],
    ) -> Vec<KeyBinding> {
        // Ideally this would return a `DoubleEndedIterator` to avoid `highest_precedence_*`
        // methods, but this can't be done very cleanly since keymap must be borrowed.
        let keymap = self.keymap.borrow();
        keymap
            .bindings_for_action_in_context(action, context_stack)
            .cloned()
            .collect()
    }

    /// Returns the highest precedence binding for the given action and context stack. This is the
    /// same as the last result of `bindings_for_action`, but more efficient than getting all bindings.
    pub(crate) fn highest_precedence_binding_for_action(
        &self,
        action: &dyn Action,
        context_stack: &[KeyContext],
    ) -> Option<KeyBinding> {
        let keymap = self.keymap.borrow();
        keymap
            .bindings_for_action_in_context(action, context_stack)
            .next_back()
            .cloned()
    }

    pub(crate) fn bindings_for_input(
        &self,
        input: &[Keystroke],
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
    ) -> (SmallVec<[KeyBinding; 1]>, bool, Vec<KeyContext>) {
        let context_stack: Vec<KeyContext> = dispatch_path
            .iter()
            .filter_map(|node_id| self.node(*node_id).context.clone())
            .collect();

        let (bindings, partial) = self
            .keymap
            .borrow()
            .bindings_for_input(input, &context_stack);
        (bindings, partial, context_stack)
    }

    /// Find the bindings that can follow the current input sequence.
    pub(crate) fn possible_next_bindings_for_input(
        &self,
        input: &[Keystroke],
        context_stack: &[KeyContext],
    ) -> Vec<KeyBinding> {
        self.keymap
            .borrow()
            .possible_next_bindings_for_input(input, context_stack)
    }

    /// dispatch_key processes the keystroke
    /// input should be set to the value of `pending` from the previous call to dispatch_key.
    /// This returns three instructions to the input handler:
    /// - bindings: any bindings to execute before processing this keystroke
    /// - pending: the new set of pending keystrokes to store
    /// - to_replay: any keystroke that had been pushed to pending, but are no-longer matched,
    ///   these should be replayed first.
    pub(crate) fn dispatch_key(
        &mut self,
        mut input: SmallVec<[Keystroke; 1]>,
        keystroke: Keystroke,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
    ) -> DispatchResult {
        input.push(keystroke.clone());
        let (bindings, pending, context_stack) = self.bindings_for_input(&input, dispatch_path);

        if pending {
            return DispatchResult {
                pending: input,
                pending_has_binding: !bindings.is_empty(),
                context_stack,
                ..Default::default()
            };
        } else if !bindings.is_empty() {
            return DispatchResult {
                bindings,
                context_stack,
                ..Default::default()
            };
        } else if input.len() == 1 {
            return DispatchResult {
                context_stack,
                ..Default::default()
            };
        }
        input.pop();

        let (suffix, mut to_replay) = self.replay_prefix(input, dispatch_path);

        let mut result = self.dispatch_key(suffix, keystroke, dispatch_path);
        to_replay.extend(result.to_replay);
        result.to_replay = to_replay;
        result
    }

    /// If the user types a matching prefix of a binding and then waits for a timeout
    /// flush_dispatch() converts any previously pending input to replay events.
    pub(crate) fn flush_dispatch(
        &mut self,
        input: SmallVec<[Keystroke; 1]>,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
    ) -> SmallVec<[Replay; 1]> {
        let (suffix, mut to_replay) = self.replay_prefix(input, dispatch_path);

        if !suffix.is_empty() {
            to_replay.extend(self.flush_dispatch(suffix, dispatch_path))
        }

        to_replay
    }

    /// Converts the longest prefix of input to a replay event and returns the rest.
    fn replay_prefix(
        &self,
        mut input: SmallVec<[Keystroke; 1]>,
        dispatch_path: &SmallVec<[DispatchNodeId; 32]>,
    ) -> (SmallVec<[Keystroke; 1]>, SmallVec<[Replay; 1]>) {
        let mut to_replay: SmallVec<[Replay; 1]> = Default::default();
        for last in (0..input.len()).rev() {
            let (bindings, _, _) = self.bindings_for_input(&input[0..=last], dispatch_path);
            if !bindings.is_empty() {
                to_replay.push(Replay {
                    keystroke: input.drain(0..=last).next_back().unwrap(),
                    bindings,
                });
                break;
            }
        }
        if to_replay.is_empty() {
            to_replay.push(Replay {
                keystroke: input.remove(0),
                ..Default::default()
            });
        }
        (input, to_replay)
    }

    /// The path from the root to `target`; empty for no target, as before the first frame.
    pub(crate) fn dispatch_path(
        &self,
        target: Option<DispatchNodeId>,
    ) -> SmallVec<[DispatchNodeId; 32]> {
        let mut dispatch_path: SmallVec<[DispatchNodeId; 32]> = SmallVec::new();
        let mut current_node_id = target;
        while let Some(node_id) = current_node_id {
            dispatch_path.push(node_id);
            current_node_id = self.nodes.get(node_id.0).and_then(|node| node.parent);
        }
        dispatch_path.reverse(); // Reverse the path so it goes from the root to the focused node.
        dispatch_path
    }

    pub(crate) fn focus_path(&self, focus_id: FocusId) -> SmallVec<[FocusId; 8]> {
        let mut focus_path: SmallVec<[FocusId; 8]> = SmallVec::new();
        let mut current_node_id = self.focusable_node_ids.get(&focus_id).copied();
        while let Some(node_id) = current_node_id {
            let node = self.node(node_id);
            if let Some(focus_id) = node.focus_id {
                focus_path.push(focus_id);
            }
            current_node_id = node.parent;
        }
        focus_path.reverse(); // Reverse the path so it goes from the root to the focused node.
        focus_path
    }

    /// The view and its ancestors, innermost first, for every place the
    /// frame mounted it.
    pub(crate) fn view_path_reversed(&self, view_id: EntityId) -> impl Iterator<Item = EntityId> {
        self.view_nodes(view_id).flat_map(|node_id| {
            std::iter::successors(Some(self.node(node_id)), |node| {
                Some(self.node(node.parent?))
            })
            .filter_map(|node| node.view_id)
        })
    }

    fn view_nodes(&self, view_id: EntityId) -> impl Iterator<Item = DispatchNodeId> {
        let latest = self.view_node_ids.get(&view_id).copied();
        let earlier = self
            .shared_view_nodes
            .iter()
            .filter(move |(id, _)| *id == view_id)
            .map(|&(_, node)| node);
        latest.into_iter().chain(earlier)
    }

    /// Whether the frame mounted any view more than once.
    pub(crate) fn has_shared_views(&self) -> bool {
        !self.shared_view_nodes.is_empty()
    }

    pub(crate) fn node(&self, node_id: DispatchNodeId) -> &DispatchNode {
        &self.nodes[node_id.0]
    }

    fn active_node(&mut self) -> &mut DispatchNode {
        let active_node_id = self.active_node_id().unwrap();
        &mut self.nodes[active_node_id.0]
    }

    pub(crate) fn focusable_node_id(&self, target: FocusId) -> Option<DispatchNodeId> {
        self.focusable_node_ids.get(&target).copied()
    }

    /// The root of the tree, or `None` before the first frame.
    pub(crate) fn root_node_id(&self) -> Option<DispatchNodeId> {
        (!self.nodes.is_empty()).then_some(DispatchNodeId(0))
    }

    pub(crate) fn active_node_id(&self) -> Option<DispatchNodeId> {
        self.node_stack.last().copied()
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        AppContext, DispatchResult, Element, ElementId, GlobalElementId, InspectorElementId,
        Keystroke, LayoutId, Style,
    };
    use core::panic;
    use smallvec::SmallVec;
    use std::{
        cell::{Cell, RefCell},
        ops::Range,
        rc::Rc,
    };

    use crate::{
        Action, ActionRegistry, App, Bounds, Context, DispatchEventResult, DispatchPhase,
        DispatchTree, Entity, FocusHandle, InputHandler, InputPreference, IntoElement, KeyBinding,
        KeyContext, KeyDownEvent, Keymap, Modifiers, Pixels, PlatformInput, PlatformWindow, Point,
        Render, Subscription, TestAppContext, UTF16Selection, Unbind, VisualContext,
        VisualTestContext, Window,
    };

    actions!(dispatch_test, [TestAction, SecondaryTestAction]);

    fn test_dispatch_tree(bindings: Vec<KeyBinding>) -> DispatchTree {
        let registry = ActionRegistry::default();

        DispatchTree::new(
            Rc::new(RefCell::new(Keymap::new(bindings))),
            Rc::new(registry),
        )
    }

    #[test]
    fn a_view_mounted_twice_keeps_both_places_and_survives_truncation() {
        let view = crate::EntityId::from;
        let mut tree = test_dispatch_tree(Vec::new());
        let mount = |tree: &mut DispatchTree, ids: &[u64]| {
            for &id in ids {
                tree.push_node();
                tree.set_view_id(view(id));
            }
            for _ in ids {
                tree.pop_node();
            }
        };
        mount(&mut tree, &[1, 9]);
        assert!(!tree.has_shared_views());
        mount(&mut tree, &[2, 9]);
        let end = tree.len();
        mount(&mut tree, &[3, 9]);
        assert!(tree.has_shared_views());
        let mut path: Vec<_> = tree.view_path_reversed(view(9)).collect();
        path.sort();
        assert_eq!(path, [1, 2, 3, 9, 9, 9].map(view));
        tree.snapshot();

        tree.truncate(end);
        assert_eq!(
            tree.view_path_reversed(view(9)).collect::<Vec<_>>(),
            [9, 2, 9, 1].map(view)
        );
        tree.snapshot();
        tree.truncate(2);
        assert!(!tree.has_shared_views());
        assert_eq!(
            tree.view_path_reversed(view(9)).collect::<Vec<_>>(),
            [9, 1].map(view)
        );
        tree.snapshot();
    }

    struct PendingInputTestView {
        focus_handle: FocusHandle,
        action_count: Rc<Cell<usize>>,
        secondary_action_count: Rc<Cell<usize>>,
    }

    #[derive(Clone)]
    struct PendingTextInputTestView {
        focus_handle: FocusHandle,
        text: Rc<RefCell<String>>,
        action_count: Rc<Cell<usize>>,
        accepts_text_input: Rc<Cell<bool>>,
    }

    impl PendingTextInputTestView {
        fn new(cx: &mut Context<Self>) -> Self {
            Self {
                focus_handle: cx.focus_handle(),
                text: Rc::default(),
                action_count: Rc::default(),
                accepts_text_input: Rc::new(Cell::new(true)),
            }
        }
    }

    impl Element for PendingTextInputTestView {
        type RequestLayoutState = ();
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            Some("pending-text-input-test".into())
        }

        fn source_location(&self) -> Option<&'static panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, Self::RequestLayoutState) {
            (window.request_layout(Style::default(), [], cx), ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut Self::RequestLayoutState,
            window: &mut Window,
            cx: &mut App,
        ) -> Self::PrepaintState {
            window.set_focus_handle(&self.focus_handle, cx);
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut Self::RequestLayoutState,
            _: &mut Self::PrepaintState,
            window: &mut Window,
            cx: &mut App,
        ) {
            let mut key_context = KeyContext::default();
            key_context.add("Terminal");
            window.set_key_context(key_context);
            window.handle_input(&self.focus_handle, self.clone(), cx);
            let action_count = self.action_count.clone();
            window.on_action(
                std::any::TypeId::of::<TestAction>(),
                move |_, phase, _, _| {
                    if phase == DispatchPhase::Bubble {
                        action_count.set(action_count.get() + 1);
                    }
                },
            );
        }
    }

    impl InputHandler for PendingTextInputTestView {
        fn accepts_text_input(&mut self, _: &mut Window, _: &mut App) -> bool {
            self.accepts_text_input.get()
        }

        fn selected_text_range(
            &mut self,
            _: bool,
            _: &mut Window,
            _: &mut App,
        ) -> Option<UTF16Selection> {
            None
        }

        fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
            None
        }

        fn text_for_range(
            &mut self,
            _: Range<usize>,
            _: &mut Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<String> {
            None
        }

        fn replace_text_in_range(
            &mut self,
            replacement_range: Option<Range<usize>>,
            text: &str,
            _: &mut Window,
            _: &mut App,
        ) {
            if replacement_range.is_some() {
                unimplemented!()
            }
            self.text.borrow_mut().push_str(text)
        }

        fn replace_and_mark_text_in_range(
            &mut self,
            replacement_range: Option<Range<usize>>,
            new_text: &str,
            _: Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) {
            if replacement_range.is_some() {
                unimplemented!()
            }
            self.text.borrow_mut().push_str(new_text)
        }

        fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}

        fn prefers_ime_for_printable_keys(&mut self, _: &mut Window, _: &mut App) -> bool {
            true
        }

        fn bounds_for_range(
            &mut self,
            _: Range<usize>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<Bounds<Pixels>> {
            None
        }

        fn character_index_for_point(
            &mut self,
            _: Point<Pixels>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<usize> {
            None
        }
    }

    impl Render for PendingTextInputTestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.clone()
        }
    }

    struct PendingInputTimeoutPauseOwner;

    impl Render for PendingInputTestView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            use crate::{InteractiveElement as _, Styled as _};
            let action_count = self.action_count.clone();
            let secondary_action_count = self.secondary_action_count.clone();
            crate::div()
                .key_context("Terminal")
                .track_focus(&self.focus_handle)
                .size_full()
                .on_action(move |_: &TestAction, _, _| {
                    action_count.set(action_count.get() + 1);
                })
                .on_action(move |_: &SecondaryTestAction, _, _| {
                    secondary_action_count.set(secondary_action_count.get() + 1);
                })
        }
    }

    fn setup_pending_input_test(
        cx: &mut TestAppContext,
        bindings: impl IntoIterator<Item = KeyBinding>,
    ) -> (&mut VisualTestContext, Rc<Cell<usize>>, Rc<Cell<usize>>) {
        cx.update(|cx| cx.bind_keys(bindings));

        let action_count = Rc::new(Cell::new(0));
        let secondary_action_count = Rc::new(Cell::new(0));
        let (view, cx) = cx.add_window_view(|_, cx| PendingInputTestView {
            focus_handle: cx.focus_handle(),
            action_count: action_count.clone(),
            secondary_action_count: secondary_action_count.clone(),
        });
        let focus_handle = cx.update(|_, cx| view.read(cx).focus_handle.clone());
        cx.update(|window, cx| {
            window.focus(&focus_handle, cx);
            window.activate_window();
        });
        cx.run_until_parked();

        (cx, action_count, secondary_action_count)
    }

    #[derive(Debug, PartialEq)]
    struct ObservedKeystroke {
        keystroke: Keystroke,
        action_name: Option<&'static str>,
        context_stack: Vec<KeyContext>,
    }

    fn capture_observed_keystrokes(
        cx: &mut VisualTestContext,
    ) -> (Rc<RefCell<Vec<ObservedKeystroke>>>, Subscription) {
        let observed_keystrokes = Rc::new(RefCell::new(Vec::new()));
        let subscription = cx.update(|_, cx| {
            cx.observe_keystrokes({
                let observed_keystrokes = observed_keystrokes.clone();
                move |event, _, _| {
                    observed_keystrokes.borrow_mut().push(ObservedKeystroke {
                        keystroke: event.keystroke.clone(),
                        action_name: event.action.as_ref().map(|action| action.name()),
                        context_stack: event.context_stack.clone(),
                    });
                }
            })
        });
        (observed_keystrokes, subscription)
    }

    fn simulate_modifier_tap(cx: &mut VisualTestContext, modifiers: Modifiers) {
        cx.simulate_modifiers_change(modifiers);
        cx.simulate_modifiers_change(Modifiers::none());
    }

    fn terminal_context() -> KeyContext {
        KeyContext::parse("Terminal").expect("valid key context")
    }

    fn setup_pending_input_timeout_test(
        cx: &mut TestAppContext,
    ) -> (&mut VisualTestContext, Rc<Cell<usize>>, Rc<Cell<usize>>) {
        setup_pending_input_test(
            cx,
            [
                KeyBinding::new("ctrl-b", TestAction, Some("Terminal")),
                KeyBinding::new("ctrl-b h", SecondaryTestAction, Some("Terminal")),
                KeyBinding::new("ctrl-b h j", TestAction, Some("Terminal")),
            ],
        )
    }

    fn query_prefers_ime_for_printable_keys(cx: &mut VisualTestContext) -> Option<bool> {
        let mut platform_window = cx.test_window(cx.window_handle());
        let mut input_handler = platform_window.take_input_handler()?;
        let prefers_ime = input_handler.query_prefers_ime_for_printable_keys();
        platform_window.set_input_handler(input_handler);
        Some(prefers_ime)
    }

    fn setup_altgr_test(
        cx: &mut TestAppContext,
    ) -> (Entity<PendingTextInputTestView>, &mut VisualTestContext) {
        let (test, cx) = cx.add_window_view(|_, cx| PendingTextInputTestView::new(cx));
        test.update_in(cx, |test, window, cx| {
            window.focus(&test.focus_handle, cx);
            window.activate_window();
            cx.bind_keys([KeyBinding::new("ctrl-alt-a", TestAction, Some("Terminal"))]);
        });
        (test, cx)
    }

    fn dispatch_altgr_key_down(
        cx: &mut VisualTestContext,
        prefer_character_input: bool,
    ) -> DispatchEventResult {
        cx.update(|window, cx| {
            window.dispatch_event(
                PlatformInput::KeyDown(KeyDownEvent {
                    keystroke: Keystroke {
                        key_char: Some("ą".into()),
                        ..Keystroke::parse("ctrl-alt-a").expect("valid keystroke")
                    },
                    is_held: false,
                    prefer_character_input,
                }),
                cx,
            )
        })
    }

    fn simulate_pending_binding(cx: &mut VisualTestContext) {
        cx.simulate_modifiers_change(crate::Modifiers::control());
        cx.simulate_keystrokes("ctrl-b");
        cx.simulate_modifiers_change(crate::Modifiers::default());
    }

    #[test]
    fn test_keybinding_for_action_bounds() {
        let tree = test_dispatch_tree(vec![KeyBinding::new(
            "cmd-n",
            TestAction,
            Some("ProjectPanel"),
        )]);

        let contexts = vec![
            KeyContext::parse("Workspace").unwrap(),
            KeyContext::parse("ProjectPanel").unwrap(),
        ];

        let keybinding = tree.bindings_for_action(&TestAction, &contexts);

        assert!(keybinding[0].action.partial_eq(&TestAction))
    }

    #[test]
    fn test_bindings_for_action_hides_targeted_unbind_in_active_context() {
        let tree = test_dispatch_tree(vec![
            KeyBinding::new("tab", TestAction, Some("Editor")),
            KeyBinding::new(
                "tab",
                Unbind("dispatch_test::TestAction".into()),
                Some("Editor && edit_prediction"),
            ),
            KeyBinding::new(
                "tab",
                SecondaryTestAction,
                Some("Editor && showing_completions"),
            ),
        ]);

        let contexts = vec![
            KeyContext::parse("Workspace").unwrap(),
            KeyContext::parse("Editor showing_completions edit_prediction").unwrap(),
        ];

        let bindings = tree.bindings_for_action(&TestAction, &contexts);
        assert!(bindings.is_empty());

        let highest = tree.highest_precedence_binding_for_action(&TestAction, &contexts);
        assert!(highest.is_none());

        let fallback_bindings = tree.bindings_for_action(&SecondaryTestAction, &contexts);
        assert_eq!(fallback_bindings.len(), 1);
        assert!(fallback_bindings[0].action.partial_eq(&SecondaryTestAction));
    }

    #[test]
    fn test_bindings_for_action_keeps_targeted_binding_outside_unbind_context() {
        let tree = test_dispatch_tree(vec![
            KeyBinding::new("tab", TestAction, Some("Editor")),
            KeyBinding::new(
                "tab",
                Unbind("dispatch_test::TestAction".into()),
                Some("Editor && edit_prediction"),
            ),
            KeyBinding::new(
                "tab",
                SecondaryTestAction,
                Some("Editor && showing_completions"),
            ),
        ]);

        let contexts = vec![
            KeyContext::parse("Workspace").unwrap(),
            KeyContext::parse("Editor").unwrap(),
        ];

        let bindings = tree.bindings_for_action(&TestAction, &contexts);
        assert_eq!(bindings.len(), 1);
        assert!(bindings[0].action.partial_eq(&TestAction));

        let highest = tree.highest_precedence_binding_for_action(&TestAction, &contexts);
        assert!(highest.is_some_and(|binding| binding.action.partial_eq(&TestAction)));
    }

    /// Models the picker preview footer scenario: a picker action is bound in
    /// `Picker > Editor`, but a base keymap binds the same chord to an editor
    /// action in `Editor`. `Picker > Editor` and `Editor` resolve at the same
    /// context depth, so at equal depth precedence is decided purely by load
    /// order (later wins). Because base keymaps load after the default keymap,
    /// the picker binding is shadowed unless it is (re)bound by an overlay that
    /// loads after the base keymap - which is exactly what
    /// `keymaps/specific-overrides*.json` does.
    #[test]
    fn test_overlay_after_base_restores_shadowed_picker_binding() {
        // SecondaryTestAction stands in for the editor/base action (e.g.
        // editor::AddSelectionBelow), TestAction for the picker action.
        let contexts = vec![
            KeyContext::parse("Picker").unwrap(),
            KeyContext::parse("Editor").unwrap(),
        ];

        // Default keymap (picker binding) followed by a base keymap that binds
        // the same chord to an editor action: the base binding wins and the
        // picker action is shadowed, so its footer tooltip renders no shortcut.
        let shadowed = test_dispatch_tree(vec![
            KeyBinding::new("ctrl-alt-down", TestAction, Some("Picker > Editor")),
            KeyBinding::new("ctrl-alt-down", SecondaryTestAction, Some("Editor")),
        ]);
        let highest = shadowed.highest_precedence_binding_for_action(&TestAction, &contexts);
        assert!(
            highest.is_none(),
            "picker binding should be shadowed by the base editor binding"
        );

        // Re-binding the picker action in an overlay loaded after the base keymap
        // restores it as the resolved binding.
        let fixed = test_dispatch_tree(vec![
            KeyBinding::new("ctrl-alt-down", TestAction, Some("Picker > Editor")),
            KeyBinding::new("ctrl-alt-down", SecondaryTestAction, Some("Editor")),
            // overlay loaded last:
            KeyBinding::new("ctrl-alt-down", TestAction, Some("Picker > Editor")),
        ]);
        let highest = fixed.highest_precedence_binding_for_action(&TestAction, &contexts);
        assert!(
            highest.is_some_and(|binding| binding.action.partial_eq(&TestAction)),
            "overlay loaded after base should restore the picker binding"
        );

        // Conversely, putting the override in the default keymap (i.e. before the
        // base keymap) does NOT help: the later base binding still wins at equal
        // depth. This is why the overlay must be loaded after the base keymap.
        let override_before_base = test_dispatch_tree(vec![
            KeyBinding::new("ctrl-alt-down", TestAction, Some("Picker > Editor")),
            KeyBinding::new("ctrl-alt-down", TestAction, Some("Picker > Editor")),
            KeyBinding::new("ctrl-alt-down", SecondaryTestAction, Some("Editor")),
        ]);
        let highest =
            override_before_base.highest_precedence_binding_for_action(&TestAction, &contexts);
        assert!(
            highest.is_none(),
            "an override loaded before the base binding cannot win the equal-depth tie"
        );
    }

    #[test]
    fn test_pending_has_binding_state() {
        let bindings = vec![
            KeyBinding::new("ctrl-b h", TestAction, None),
            KeyBinding::new("space", TestAction, Some("ContextA")),
            KeyBinding::new("space f g", TestAction, Some("ContextB")),
        ];
        let mut tree = test_dispatch_tree(bindings);

        type DispatchPath = SmallVec<[super::DispatchNodeId; 32]>;
        fn dispatch(
            tree: &mut DispatchTree,
            pending: SmallVec<[Keystroke; 1]>,
            key: &'static str,
            path: &DispatchPath,
        ) -> DispatchResult {
            tree.dispatch_key(pending, Keystroke::parse(key).unwrap(), path)
        }

        let dispatch_path: DispatchPath = SmallVec::new();
        let result = dispatch(&mut tree, SmallVec::new(), "ctrl-b", &dispatch_path);
        assert_eq!(result.pending.len(), 1);
        assert!(!result.pending_has_binding);

        let result = dispatch(&mut tree, result.pending, "h", &dispatch_path);
        assert_eq!(result.pending.len(), 0);
        assert_eq!(result.bindings.len(), 1);
        assert!(!result.pending_has_binding);

        let node_id = tree.push_node();
        tree.set_key_context(KeyContext::parse("ContextB").unwrap());
        tree.pop_node();

        let dispatch_path = tree.dispatch_path(Some(node_id));
        let result = dispatch(&mut tree, SmallVec::new(), "space", &dispatch_path);

        assert_eq!(result.pending.len(), 1);
        assert!(!result.pending_has_binding);
    }

    #[crate::test]
    fn test_pending_input_observers_notified_on_focus_change_and_blur(cx: &mut TestAppContext) {
        #[derive(Clone)]
        struct CustomElement {
            focus_handle: FocusHandle,
            text: Rc<RefCell<String>>,
        }

        impl CustomElement {
            fn new(cx: &mut Context<Self>) -> Self {
                Self {
                    focus_handle: cx.focus_handle(),
                    text: Rc::default(),
                }
            }
        }

        impl Element for CustomElement {
            type RequestLayoutState = ();

            type PrepaintState = ();

            fn id(&self) -> Option<ElementId> {
                Some("custom".into())
            }

            fn source_location(&self) -> Option<&'static panic::Location<'static>> {
                None
            }

            fn request_layout(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                window: &mut Window,
                cx: &mut App,
            ) -> (LayoutId, Self::RequestLayoutState) {
                (window.request_layout(Style::default(), [], cx), ())
            }

            fn prepaint(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                _: Bounds<Pixels>,
                _: &mut Self::RequestLayoutState,
                window: &mut Window,
                cx: &mut App,
            ) -> Self::PrepaintState {
                window.set_focus_handle(&self.focus_handle, cx);
            }

            fn paint(
                &mut self,
                _: Option<&GlobalElementId>,
                _: Option<&InspectorElementId>,
                _: Bounds<Pixels>,
                _: &mut Self::RequestLayoutState,
                _: &mut Self::PrepaintState,
                window: &mut Window,
                cx: &mut App,
            ) {
                let mut key_context = KeyContext::default();
                key_context.add("Terminal");
                window.set_key_context(key_context);
                window.handle_input(&self.focus_handle, self.clone(), cx);
                window.on_action(std::any::TypeId::of::<TestAction>(), |_, _, _, _| {});
            }
        }

        impl InputHandler for CustomElement {
            fn selected_text_range(
                &mut self,
                _: bool,
                _: &mut Window,
                _: &mut App,
            ) -> Option<UTF16Selection> {
                None
            }

            fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
                None
            }

            fn text_for_range(
                &mut self,
                _: Range<usize>,
                _: &mut Option<Range<usize>>,
                _: &mut Window,
                _: &mut App,
            ) -> Option<String> {
                None
            }

            fn replace_text_in_range(
                &mut self,
                replacement_range: Option<Range<usize>>,
                text: &str,
                _: &mut Window,
                _: &mut App,
            ) {
                if replacement_range.is_some() {
                    unimplemented!()
                }
                self.text.borrow_mut().push_str(text)
            }

            fn replace_and_mark_text_in_range(
                &mut self,
                replacement_range: Option<Range<usize>>,
                new_text: &str,
                _: Option<Range<usize>>,
                _: &mut Window,
                _: &mut App,
            ) {
                if replacement_range.is_some() {
                    unimplemented!()
                }
                self.text.borrow_mut().push_str(new_text)
            }

            fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}

            fn bounds_for_range(
                &mut self,
                _: Range<usize>,
                _: &mut Window,
                _: &mut App,
            ) -> Option<Bounds<Pixels>> {
                None
            }

            fn character_index_for_point(
                &mut self,
                _: Point<Pixels>,
                _: &mut Window,
                _: &mut App,
            ) -> Option<usize> {
                None
            }
        }

        impl Render for CustomElement {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.clone()
            }
        }

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new("ctrl-b", TestAction, Some("Terminal"))]);
            cx.bind_keys([KeyBinding::new("ctrl-b h", TestAction, Some("Terminal"))]);
            cx.bind_keys([KeyBinding::new("ctrl-d", TestAction, None)]);
            cx.bind_keys([KeyBinding::new("ctrl-d h", TestAction, None)]);
        });

        let (test, cx) = cx.add_window_view(|_, cx| CustomElement::new(cx));
        let focus_handle = test.update(cx, |test, _| test.focus_handle.clone());

        let pending_input_changed_count = Rc::new(RefCell::new(0usize));
        let pending_input_changed_count_for_observer = pending_input_changed_count.clone();

        struct PendingInputObserver {
            _subscription: Subscription,
        }

        let _observer = cx.update(|window, cx| {
            cx.new(|cx| PendingInputObserver {
                _subscription: cx.observe_pending_input(window, move |_, _, _| {
                    *pending_input_changed_count_for_observer.borrow_mut() += 1;
                }),
            })
        });

        cx.update(|window, cx| {
            window.focus(&focus_handle, cx);
            window.activate_window();
        });

        cx.simulate_keystrokes("ctrl-b");

        let count_after_pending = Rc::new(RefCell::new(0usize));
        let count_after_pending_for_assertion = count_after_pending.clone();

        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            *count_after_pending.borrow_mut() = *pending_input_changed_count.borrow();
            assert!(*count_after_pending.borrow() > 0);

            window.focus(&cx.focus_handle(), cx);

            assert!(!window.has_pending_keystrokes());
        });

        // Focus-triggered pending-input notifications are deferred to the end of the current
        // effect cycle, so the observer callback should run after the focus update completes.
        cx.update(|_, _| {
            let count_after_focus_change = *pending_input_changed_count.borrow();
            assert!(count_after_focus_change > *count_after_pending_for_assertion.borrow());
        });
        assert_eq!(
            cx.test_window(cx.window_handle())
                .text_input_state_changes(),
            [
                crate::TextInputStateChange::FocusGained,
                crate::TextInputStateChange::FocusLost,
            ]
        );

        cx.update(|window, cx| window.focus(&focus_handle, cx));
        cx.simulate_keystrokes("ctrl-b");
        let count_before_blur = *pending_input_changed_count.borrow();

        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            window.blur(cx);
            assert!(!window.has_pending_keystrokes());
            assert!(window.pending_input_is_none());
        });

        cx.update(|_, _| {
            assert!(*pending_input_changed_count.borrow() > count_before_blur);
        });

        let temporary_focus = cx.update(|window, cx| {
            let handle = cx.focus_handle();
            window.focus(&handle, cx);
            handle
        });
        cx.simulate_keystrokes("ctrl-d");
        cx.update(|window, _| assert!(window.has_pending_keystrokes()));
        let count_before_drop = *pending_input_changed_count.borrow();
        cx.update(|_, _| drop(temporary_focus));
        cx.update(|window, _| assert!(window.pending_input_is_none()));
        assert_eq!(*pending_input_changed_count.borrow(), count_before_drop + 1);

        cx.update(|window, cx| window.disable_focus(cx));
        cx.simulate_keystrokes("ctrl-d");

        cx.update(|window, cx| {
            assert!(window.has_pending_keystrokes());
            window.blur(cx);
            assert!(window.pending_input_is_none());
        });
    }

    #[crate::test]
    fn test_standalone_modifier_dispatch(cx: &mut TestAppContext) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        let intercepted_keystrokes = Rc::new(RefCell::new(Vec::new()));
        let should_consume = Rc::new(Cell::new(true));
        let terminal_context = terminal_context();
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);
        let _interceptor = cx.update(|_, cx| {
            cx.intercept_keystrokes({
                let intercepted_keystrokes = intercepted_keystrokes.clone();
                let should_consume = should_consume.clone();
                let terminal_context = terminal_context.clone();
                move |event, _, cx| {
                    assert!(event.action.is_none());
                    assert_eq!(event.context_stack, vec![terminal_context.clone()]);
                    intercepted_keystrokes
                        .borrow_mut()
                        .push(event.keystroke.clone());
                    if should_consume.get() {
                        cx.stop_propagation();
                    }
                }
            })
        });
        let shift = Keystroke::parse("shift").expect("valid keystroke");

        // Pressing Shift is not a keystroke. Consuming its recognized release suppresses
        // the binding.
        cx.simulate_modifiers_change(Modifiers::shift());
        assert!(intercepted_keystrokes.borrow().is_empty());
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(
            intercepted_keystrokes.borrow().as_slice(),
            std::slice::from_ref(&shift)
        );
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // Without consumption, the same recognized release reaches keymap dispatch.
        should_consume.set(false);
        intercepted_keystrokes.borrow_mut().clear();
        cx.simulate_modifiers_change(Modifiers::shift());
        assert!(intercepted_keystrokes.borrow().is_empty());
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(
            intercepted_keystrokes.borrow().as_slice(),
            std::slice::from_ref(&shift)
        );
        assert_eq!(action_count.get(), 1);
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: shift,
                action_name: Some(TestAction.name()),
                context_stack: vec![terminal_context],
            }]
        );
    }

    #[crate::test]
    fn test_unbound_standalone_modifier_observation(cx: &mut TestAppContext) {
        let (cx, _, _) = setup_pending_input_test(cx, []);
        let terminal_context = terminal_context();
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);

        for (modifiers, key) in [
            (Modifiers::shift(), "shift"),
            (Modifiers::control(), "ctrl"),
            (Modifiers::alt(), "alt"),
            (Modifiers::command(), "cmd"),
            (Modifiers::function(), "fn"),
        ] {
            observed_keystrokes.borrow_mut().clear();
            cx.simulate_modifiers_change(modifiers);
            assert!(
                observed_keystrokes.borrow().is_empty(),
                "modifier press must not notify observers"
            );
            cx.simulate_modifiers_change(Modifiers::none());
            assert_eq!(
                observed_keystrokes.borrow().as_slice(),
                &[ObservedKeystroke {
                    keystroke: Keystroke::parse(key).expect("valid modifier"),
                    action_name: None,
                    context_stack: vec![terminal_context.clone()],
                }]
            );
        }
    }

    #[crate::test]
    fn test_raw_modifier_handler_can_suppress_observation(cx: &mut TestAppContext) {
        struct ModifierListenerTestView {
            focus_handle: FocusHandle,
            consume: Rc<Cell<bool>>,
            releases: Rc<Cell<usize>>,
        }

        impl Render for ModifierListenerTestView {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                use crate::{InteractiveElement as _, Styled as _};
                let consume = self.consume.clone();
                let releases = self.releases.clone();
                crate::div()
                    .key_context("Terminal")
                    .track_focus(&self.focus_handle)
                    .size_full()
                    .on_action(|_: &TestAction, _, cx| cx.propagate())
                    .on_modifiers_changed(move |event, _, cx| {
                        if !event.modifiers.modified() {
                            releases.set(releases.get() + 1);
                            if consume.get() {
                                cx.stop_propagation();
                            }
                        }
                    })
            }
        }

        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        });
        let consume = Rc::new(Cell::new(true));
        let releases = Rc::new(Cell::new(0));
        let (view, cx) = cx.add_window_view(|_, cx| ModifierListenerTestView {
            focus_handle: cx.focus_handle(),
            consume: consume.clone(),
            releases: releases.clone(),
        });
        cx.update(|window, cx| {
            let focus_handle = view.read(cx).focus_handle.clone();
            window.focus(&focus_handle, cx);
            window.activate_window();
        });
        cx.run_until_parked();
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);

        simulate_modifier_tap(cx, Modifiers::shift());
        assert_eq!(releases.get(), 1);
        assert!(observed_keystrokes.borrow().is_empty());

        consume.set(false);
        simulate_modifier_tap(cx, Modifiers::shift());
        assert_eq!(releases.get(), 2);
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: Keystroke::parse("shift").expect("valid modifier"),
                action_name: None,
                context_stack: vec![terminal_context()],
            }]
        );
    }

    #[crate::test]
    fn test_pending_modifier_observed_when_binding_resolves(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_test(
            cx,
            [
                KeyBinding::new("shift", TestAction, Some("Terminal")),
                KeyBinding::new("shift f1", SecondaryTestAction, Some("Terminal")),
            ],
        );
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);

        simulate_modifier_tap(cx, Modifiers::shift());
        assert!(observed_keystrokes.borrow().is_empty());
        assert_eq!(action_count.get(), 0);

        cx.executor().advance_clock(crate::PENDING_INPUT_TIMEOUT);
        cx.run_until_parked();
        assert_eq!(action_count.get(), 1);
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: Keystroke::parse("shift").expect("valid modifier"),
                action_name: Some(TestAction.name()),
                context_stack: Vec::new(),
            }]
        );

        observed_keystrokes.borrow_mut().clear();
        simulate_modifier_tap(cx, Modifiers::shift());
        assert!(observed_keystrokes.borrow().is_empty());
        cx.simulate_keystrokes("f1");
        assert_eq!(action_count.get(), 1);
        assert_eq!(secondary_action_count.get(), 1);
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: Keystroke::parse("f1").expect("valid key"),
                action_name: Some(SecondaryTestAction.name()),
                context_stack: vec![terminal_context()],
            }]
        );
    }

    #[crate::test]
    fn test_combined_shortcut_has_no_standalone_modifier(cx: &mut TestAppContext) {
        let (cx, action_count, _) = setup_pending_input_test(
            cx,
            [
                KeyBinding::new("shift", TestAction, Some("Terminal")),
                KeyBinding::new("shift-f1", TestAction, Some("Terminal")),
            ],
        );
        let intercepted_keystrokes = Rc::new(RefCell::new(Vec::new()));
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);
        let _interceptor = cx.update(|_, cx| {
            cx.intercept_keystrokes({
                let intercepted_keystrokes = intercepted_keystrokes.clone();
                move |event, _, _| {
                    intercepted_keystrokes
                        .borrow_mut()
                        .push(event.keystroke.clone());
                }
            })
        });

        // Shift-F1 is the only keystroke. Releasing Shift must not emit a second one.
        cx.simulate_modifiers_change(Modifiers::shift());
        assert!(intercepted_keystrokes.borrow().is_empty());
        cx.simulate_keystrokes("shift-f1");
        cx.simulate_modifiers_change(Modifiers::none());

        let shift_f1 = Keystroke::parse("shift-f1").expect("valid keystroke");
        assert_eq!(
            intercepted_keystrokes.borrow().as_slice(),
            std::slice::from_ref(&shift_f1)
        );
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: shift_f1,
                action_name: Some(TestAction.name()),
                context_stack: vec![terminal_context()],
            }]
        );
        assert_eq!(action_count.get(), 1);
    }

    #[crate::test]
    fn test_pointer_and_capslock_input_cancel_pending_modifier_tap(cx: &mut TestAppContext) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);

        // MouseDown while Shift is held cancels the pending modifier tap.
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_mouse_down(
            crate::point(crate::px(10.0), crate::px(10.0)),
            crate::MouseButton::Left,
            Modifiers::shift(),
        );
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // Scroll while Shift is held cancels the pending modifier tap.
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_event(crate::ScrollEvent {
            modifiers: Modifiers::shift(),
            ..Default::default()
        });
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // Toggling Caps Lock while Shift is held cancels the pending modifier tap.
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_event(crate::ModifiersChangedEvent {
            modifiers: Modifiers::shift(),
            capslock: crate::Capslock { on: true },
        });
        cx.simulate_event(crate::ModifiersChangedEvent {
            modifiers: Modifiers::none(),
            capslock: crate::Capslock { on: true },
        });
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // A clean Shift tap afterwards still synthesizes a standalone keystroke.
        cx.simulate_event(crate::ModifiersChangedEvent {
            modifiers: Modifiers::shift(),
            capslock: crate::Capslock { on: true },
        });
        cx.simulate_event(crate::ModifiersChangedEvent {
            modifiers: Modifiers::none(),
            capslock: crate::Capslock { on: true },
        });
        assert_eq!(action_count.get(), 1);
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: Keystroke::parse("shift").expect("valid modifier"),
                action_name: Some(TestAction.name()),
                context_stack: vec![terminal_context()],
            }]
        );
    }

    #[crate::test]
    fn test_drag_motion_cancels_modifier_tap_but_passive_motion_does_not(cx: &mut TestAppContext) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        let start = crate::point(crate::px(10.), crate::px(10.));
        let end = crate::point(crate::px(30.), crate::px(30.));
        cx.simulate_mouse_down(start, crate::MouseButton::Left, Modifiers::none());
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_mouse_move(end, crate::MouseButton::Left, Modifiers::shift());
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(action_count.get(), 0);
        assert!(!cx.update(|window, _| window.last_input_was_keyboard()));
        cx.simulate_mouse_up(end, crate::MouseButton::Left, Modifiers::none());

        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_mouse_move(start, None, Modifiers::shift());
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(action_count.get(), 1);
    }

    #[crate::test]
    fn test_external_drag_and_drop_cancel_modifier_taps(cx: &mut TestAppContext) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        let position = crate::point(crate::px(10.), crate::px(10.));
        cx.simulate_event(crate::FileDropEvent::Entered {
            position,
            paths: crate::ExternalPaths(smallvec::smallvec!["file.txt".into()]),
        });
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_event(crate::FileDropEvent::Pending { position });
        cx.simulate_modifiers_change(Modifiers::none());
        let after_motion = action_count.get();
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_event(crate::FileDropEvent::Submit { position });
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!((after_motion, action_count.get()), (0, 0));
        assert!(!cx.update(|window, _| window.last_input_was_keyboard()));
    }

    #[crate::test]
    fn test_capslock_change_and_modifier_press_in_one_event(cx: &mut TestAppContext) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        cx.simulate_event(crate::ModifiersChangedEvent {
            modifiers: Modifiers::shift(),
            capslock: crate::Capslock { on: true },
        });
        cx.simulate_capslock_change(true);
        assert_eq!(action_count.get(), 0);
    }

    #[crate::test]
    fn test_inactive_window_and_activation_change_cancel_pending_modifier_tap(
        cx: &mut TestAppContext,
    ) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);
        let (observed_keystrokes, _observer) = capture_observed_keystrokes(cx);

        // Losing and regaining activation while Shift is held resets pending modifier state.
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.deactivate_window();
        assert!(!cx.update(|window, _| window.is_window_active()));
        cx.update(|window, _| window.activate_window());
        cx.run_until_parked();
        assert!(cx.update(|window, _| window.is_window_active()));
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // Modifier changes while inactive never synthesize a standalone tap.
        cx.deactivate_window();
        assert!(!cx.update(|window, _| window.is_window_active()));
        simulate_modifier_tap(cx, Modifiers::shift());
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // Holding Shift while inactive, then activating and releasing Shift, does not synthesize a tap.
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.update(|window, _| window.activate_window());
        cx.run_until_parked();
        cx.simulate_modifiers_change(Modifiers::none());
        assert_eq!(action_count.get(), 0);
        assert!(observed_keystrokes.borrow().is_empty());

        // Once active again, a standalone Shift tap dispatches normally.
        simulate_modifier_tap(cx, Modifiers::shift());
        assert_eq!(action_count.get(), 1);
        assert_eq!(
            observed_keystrokes.borrow().as_slice(),
            &[ObservedKeystroke {
                keystroke: Keystroke::parse("shift").expect("valid modifier"),
                action_name: Some(TestAction.name()),
                context_stack: vec![terminal_context()],
            }]
        );
    }

    #[crate::test]
    fn test_standalone_modifier_tap_switches_input_modality_to_keyboard(cx: &mut TestAppContext) {
        let (cx, action_count, _) =
            setup_pending_input_test(cx, [KeyBinding::new("shift", TestAction, Some("Terminal"))]);

        cx.simulate_click(
            crate::point(crate::px(10.0), crate::px(10.0)),
            Modifiers::none(),
        );
        assert!(!cx.update(|window, _| window.last_input_was_keyboard()));

        // Cancelled modifier input keeps pointer modality.
        cx.simulate_modifiers_change(Modifiers::shift());
        cx.simulate_event(crate::ScrollEvent {
            modifiers: Modifiers::shift(),
            ..Default::default()
        });
        cx.simulate_modifiers_change(Modifiers::none());
        assert!(!cx.update(|window, _| window.last_input_was_keyboard()));
        assert_eq!(action_count.get(), 0);

        // Pressing a modifier alone does not switch modality until release synthesizes the tap.
        cx.simulate_modifiers_change(Modifiers::shift());
        assert!(!cx.update(|window, _| window.last_input_was_keyboard()));
        cx.simulate_modifiers_change(Modifiers::none());
        assert!(cx.update(|window, _| window.last_input_was_keyboard()));
        assert_eq!(action_count.get(), 1);
    }

    #[crate::test]
    fn test_keystroke_input_preference(cx: &mut TestAppContext) {
        let (test, cx) = setup_altgr_test(cx);
        let intercepted_preferences = Rc::new(RefCell::new(Vec::new()));
        let observed_preferences = Rc::new(RefCell::new(Vec::new()));
        let _interceptor = cx.update(|_, cx| {
            cx.intercept_keystrokes({
                let intercepted_preferences = intercepted_preferences.clone();
                move |event, _, _| {
                    intercepted_preferences
                        .borrow_mut()
                        .push(event.input_preference);
                }
            })
        });
        let _observer = cx.update(|_, cx| {
            cx.observe_keystrokes({
                let observed_preferences = observed_preferences.clone();
                move |event, _, _| {
                    observed_preferences
                        .borrow_mut()
                        .push(event.input_preference);
                }
            })
        });

        for (prefer_character_input, accepts_text_input, input_preference) in [
            (true, true, InputPreference::CharacterInput),
            (false, true, InputPreference::KeyBindings),
            (true, false, InputPreference::KeyBindings),
            (false, false, InputPreference::KeyBindings),
        ] {
            test.update(cx, |test, _| {
                test.accepts_text_input.set(accepts_text_input);
                test.action_count.set(0);
            });
            intercepted_preferences.borrow_mut().clear();
            observed_preferences.borrow_mut().clear();
            let result = dispatch_altgr_key_down(cx, prefer_character_input);
            assert_eq!(
                result.propagate,
                input_preference == InputPreference::CharacterInput
            );
            assert_eq!(
                intercepted_preferences.borrow().as_slice(),
                &[input_preference]
            );
            assert_eq!(
                observed_preferences.borrow().as_slice(),
                &[input_preference]
            );
            test.read_with(cx, |test, _| {
                assert_eq!(
                    test.action_count.get(),
                    usize::from(input_preference == InputPreference::KeyBindings)
                );
            });
        }
    }

    #[crate::test]
    fn test_input_preference_rechecked_after_interception(cx: &mut TestAppContext) {
        let (test, cx) = setup_altgr_test(cx);
        let accepts_text_input = test.read_with(cx, |test, _| test.accepts_text_input.clone());
        let _interceptor = cx.update(|_, cx| {
            cx.intercept_keystrokes({
                let accepts_text_input = accepts_text_input.clone();
                move |event, _, _| {
                    assert_eq!(
                        event.input_preference == InputPreference::CharacterInput,
                        accepts_text_input.get()
                    );
                    accepts_text_input.set(!accepts_text_input.get());
                }
            })
        });
        let observed_preferences = Rc::new(RefCell::new(Vec::new()));
        let _observer = cx.update(|_, cx| {
            cx.observe_keystrokes({
                let observed_preferences = observed_preferences.clone();
                move |event, _, _| {
                    observed_preferences
                        .borrow_mut()
                        .push(event.input_preference);
                }
            })
        });

        for (initially_accepts_text_input, observed_preference) in [
            (true, InputPreference::KeyBindings),
            (false, InputPreference::CharacterInput),
        ] {
            accepts_text_input.set(initially_accepts_text_input);
            test.update(cx, |test, _| test.action_count.set(0));
            observed_preferences.borrow_mut().clear();
            let result = dispatch_altgr_key_down(cx, true);
            assert_eq!(result.propagate, !initially_accepts_text_input);
            assert_eq!(
                observed_preferences.borrow().as_slice(),
                &[observed_preference]
            );
            test.read_with(cx, |test, _| {
                assert_eq!(
                    test.action_count.get(),
                    usize::from(initially_accepts_text_input)
                );
            });
        }
    }

    #[crate::test]
    fn test_keystroke_interceptors_can_consume_preferred_character_input(cx: &mut TestAppContext) {
        let (test, cx) = setup_altgr_test(cx);
        let intercepted = Rc::new(Cell::new(false));
        let _interceptor = cx.update(|_, cx| {
            cx.intercept_keystrokes({
                let intercepted = intercepted.clone();
                move |event, _, cx| {
                    assert_eq!(event.input_preference, InputPreference::CharacterInput);
                    intercepted.set(true);
                    cx.stop_propagation();
                }
            })
        });

        let result = dispatch_altgr_key_down(cx, true);
        assert!(intercepted.get());
        assert!(!result.propagate);
        test.read_with(cx, |test, _| assert_eq!(test.action_count.get(), 0));
    }

    #[crate::test]
    fn test_consumed_modifier_preserves_pending_input(cx: &mut TestAppContext) {
        let (test, cx) = cx.add_window_view(|_, cx| PendingTextInputTestView::new(cx));
        test.update_in(cx, |test, window, cx| {
            window.focus(&test.focus_handle, cx);
            window.activate_window();
        });
        let _subscription = cx.update(|_, cx| {
            cx.intercept_keystrokes(|event, _, cx| {
                if event.keystroke.key == "shift" {
                    cx.stop_propagation();
                }
            })
        });

        // Exercise both paths that processing Shift would take: completing `j shift`, and
        // replaying `j` when `j k` no longer matches.
        for binding in ["j shift", "j k"] {
            cx.update(|_, cx| {
                cx.clear_key_bindings();
                cx.bind_keys([KeyBinding::new(binding, TestAction, Some("Terminal"))]);
            });
            test.update(cx, |test, _| test.text.borrow_mut().clear());
            cx.simulate_keystrokes("j");
            cx.executor()
                .advance_clock(crate::PENDING_INPUT_TIMEOUT / 2);
            cx.run_until_parked();
            let pending_keystrokes = cx.update(|window, _| {
                window
                    .pending_input()
                    .expect("pending input")
                    .keystrokes()
                    .to_vec()
            });

            // Consuming Shift must not complete or replay the pending `j`.
            cx.simulate_modifiers_change(Modifiers::shift());
            cx.simulate_modifiers_change(Modifiers::none());
            cx.update(|window, _| {
                let pending_input = window.pending_input().expect("pending input");
                assert_eq!(pending_input.keystrokes(), pending_keystrokes);
                assert!(pending_input.timeout().is_some());
            });
            test.update(cx, |test, _| {
                assert_eq!(test.action_count.get(), 0);
                assert_eq!(test.text.borrow().as_str(), "");
            });

            // The unchanged timeout should replay `j` after its remaining half.
            cx.executor()
                .advance_clock(crate::PENDING_INPUT_TIMEOUT / 2);
            cx.run_until_parked();
            cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
            test.update(cx, |test, _| {
                assert_eq!(test.action_count.get(), 0);
                assert_eq!(test.text.borrow().as_str(), "j");
            });
        }
    }

    #[crate::test]
    fn test_printable_pending_input_replays_on_timeout(cx: &mut TestAppContext) {
        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new("j k", TestAction, Some("Terminal"))]);
        });
        let (test, cx) = cx.add_window_view(|_, cx| PendingTextInputTestView::new(cx));
        let focus_handle = test.update(cx, |test, _| test.focus_handle.clone());
        cx.update(|window, cx| {
            window.focus(&focus_handle, cx);
            window.activate_window();
        });

        cx.simulate_keystrokes("j");

        cx.update(|window, _| {
            let pending_input = window.pending_input().expect("pending input");
            assert_eq!(pending_input.keystrokes().len(), 1);
            assert!(pending_input.timeout().is_some());
        });
        test.update(cx, |test, _| {
            assert_eq!(test.action_count.get(), 0);
            assert_eq!(test.text.borrow().as_str(), "");
        });

        cx.executor().advance_clock(crate::PENDING_INPUT_TIMEOUT);
        cx.run_until_parked();

        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        test.update(cx, |test, _| {
            assert_eq!(test.action_count.get(), 0);
            assert_eq!(test.text.borrow().as_str(), "j");
        });
    }

    #[crate::test]
    fn test_pending_input_timeout_dispatches_shorter_binding(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_timeout_test(cx);
        simulate_pending_binding(cx);
        cx.update(|window, _| {
            assert_eq!(
                window
                    .pending_input()
                    .map(|pending_input| pending_input.keystrokes().len()),
                Some(1)
            );
            assert_eq!(
                window
                    .pending_input()
                    .and_then(|pending_input| pending_input.timeout())
                    .map(|timeout| timeout.duration()),
                Some(crate::PENDING_INPUT_TIMEOUT)
            );
        });
        assert_eq!(action_count.get(), 0);

        // Emulate a countdown indicator re-rendering the window while waiting for the timeout.
        for _ in 0..10 {
            cx.executor()
                .advance_clock(crate::PENDING_INPUT_TIMEOUT / 10);
            cx.update(|window, _| window.refresh());
            cx.run_until_parked();
        }

        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 1);
        assert_eq!(secondary_action_count.get(), 0);
    }

    #[crate::test]
    fn test_running_pending_input_timeout_resets_when_binding_advances(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_timeout_test(cx);
        simulate_pending_binding(cx);

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 4 / 5);
        cx.run_until_parked();
        cx.simulate_keystrokes("h");
        cx.run_until_parked();

        cx.update(|window, cx| {
            let pending_input = window.pending_input().expect("pending input");
            let timeout = pending_input.timeout().expect("pending input timeout");
            assert_eq!(pending_input.keystrokes().len(), 2);
            assert!(!timeout.is_paused());
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT);
        });

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT / 5);
        cx.run_until_parked();
        cx.update(|window, _| assert!(window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 0);
        assert_eq!(secondary_action_count.get(), 0);

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 4 / 5);
        cx.run_until_parked();
        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 0);
        assert_eq!(secondary_action_count.get(), 1);
    }

    #[crate::test]
    fn test_pending_input_timeout_starts_when_binding_becomes_ambiguous(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_test(
            cx,
            [
                KeyBinding::new("ctrl-b h", SecondaryTestAction, Some("Terminal")),
                KeyBinding::new("ctrl-b h j", TestAction, Some("Terminal")),
            ],
        );
        simulate_pending_binding(cx);

        cx.update(|window, _| {
            let pending_input = window.pending_input().expect("pending input");
            assert_eq!(pending_input.keystrokes().len(), 1);
            assert!(pending_input.timeout().is_none());
        });

        cx.simulate_keystrokes("h");
        cx.run_until_parked();
        cx.update(|window, cx| {
            let pending_input = window.pending_input().expect("pending input");
            let timeout = pending_input.timeout().expect("pending input timeout");
            assert_eq!(pending_input.keystrokes().len(), 2);
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT);
        });

        cx.executor().advance_clock(crate::PENDING_INPUT_TIMEOUT);
        cx.run_until_parked();
        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 0);
        assert_eq!(secondary_action_count.get(), 1);
    }

    #[crate::test]
    fn test_invalid_continuation_while_timeout_paused_replays_pending_input(
        cx: &mut TestAppContext,
    ) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_test(
            cx,
            [
                KeyBinding::new("ctrl-b", TestAction, Some("Terminal")),
                KeyBinding::new("ctrl-b h", SecondaryTestAction, Some("Terminal")),
                KeyBinding::new("x", SecondaryTestAction, Some("Terminal")),
            ],
        );
        simulate_pending_binding(cx);
        let pause_owner = cx.update(|_, cx| cx.new(|_| PendingInputTimeoutPauseOwner));
        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, true, cx));
        });
        cx.run_until_parked();

        cx.simulate_keystrokes("x");
        cx.run_until_parked();

        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 1);
        assert_eq!(secondary_action_count.get(), 1);

        drop(pause_owner);
        cx.update(|_, _| {});
        cx.run_until_parked();
        cx.executor().advance_clock(crate::PENDING_INPUT_TIMEOUT);
        cx.run_until_parked();

        cx.update(|window, _| assert!(window.pending_input_is_none()));
        assert_eq!(action_count.get(), 1);
        assert_eq!(secondary_action_count.get(), 1);
    }

    #[crate::test]
    fn test_pending_input_timeout_pauses_and_resumes(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_timeout_test(cx);
        simulate_pending_binding(cx);

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 7 / 10);
        cx.run_until_parked();

        let pause_owner = cx.update(|_, cx| cx.new(|_| PendingInputTimeoutPauseOwner));
        let other_owner = cx.update(|_, cx| cx.new(|_| PendingInputTimeoutPauseOwner));
        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, true, cx));
            assert!(!window.set_pending_input_timeout_paused(&pause_owner, true, cx));
            assert!(!window.set_pending_input_timeout_paused(&other_owner, false, cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            let timeout = window
                .pending_input()
                .and_then(|pending_input| pending_input.timeout())
                .expect("pending input timeout");
            assert!(timeout.is_paused());
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT * 3 / 10);
        });

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 2);
        cx.run_until_parked();
        cx.update(|window, _| assert!(window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 0);

        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, false, cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            let timeout = window
                .pending_input()
                .and_then(|pending_input| pending_input.timeout())
                .expect("pending input timeout");
            assert!(!timeout.is_paused());
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT * 3 / 10);
        });

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 3 / 10);
        cx.run_until_parked();

        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 1);
        assert_eq!(secondary_action_count.get(), 0);
    }

    #[crate::test]
    fn test_pending_input_timeout_resumes_when_owner_is_released(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_timeout_test(cx);
        simulate_pending_binding(cx);

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 7 / 10);
        cx.run_until_parked();

        let pause_owner = cx.update(|_, cx| cx.new(|_| PendingInputTimeoutPauseOwner));
        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, true, cx));
        });
        cx.run_until_parked();

        drop(pause_owner);
        cx.update(|_, _| {});
        cx.run_until_parked();
        cx.update(|window, cx| {
            let timeout = window
                .pending_input()
                .and_then(|pending_input| pending_input.timeout())
                .expect("pending input timeout");
            assert!(!timeout.is_paused());
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT * 3 / 10);
        });

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 3 / 10);
        cx.run_until_parked();

        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 1);
        assert_eq!(secondary_action_count.get(), 0);
    }

    #[crate::test]
    fn test_pending_input_timeout_resets_when_binding_advances(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_timeout_test(cx);
        simulate_pending_binding(cx);
        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT / 2);
        cx.run_until_parked();
        let pause_owner = cx.update(|_, cx| cx.new(|_| PendingInputTimeoutPauseOwner));
        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, true, cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            let timeout = window
                .pending_input()
                .and_then(|pending_input| pending_input.timeout())
                .expect("pending input timeout");
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT / 2);
        });

        cx.simulate_keystrokes("h");
        cx.run_until_parked();
        cx.update(|window, cx| {
            let pending_input = window.pending_input().expect("pending input");
            let timeout = pending_input.timeout().expect("pending input timeout");
            assert_eq!(pending_input.keystrokes().len(), 2);
            assert!(timeout.is_paused());
            assert_eq!(timeout.remaining(cx), crate::PENDING_INPUT_TIMEOUT);
        });

        cx.executor()
            .advance_clock(crate::PENDING_INPUT_TIMEOUT * 2);
        cx.run_until_parked();
        cx.update(|window, _| assert!(window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 0);
        assert_eq!(secondary_action_count.get(), 0);

        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, false, cx));
        });
        cx.run_until_parked();
        cx.executor().advance_clock(crate::PENDING_INPUT_TIMEOUT);
        cx.run_until_parked();

        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(action_count.get(), 0);
        assert_eq!(secondary_action_count.get(), 1);
    }

    #[crate::test]
    fn test_clearing_pending_input_invalidates_timeout_pause(cx: &mut TestAppContext) {
        let (cx, action_count, secondary_action_count) = setup_pending_input_timeout_test(cx);
        simulate_pending_binding(cx);
        let pause_owner = cx.update(|_, cx| cx.new(|_| PendingInputTimeoutPauseOwner));
        cx.update(|window, cx| {
            assert!(window.set_pending_input_timeout_paused(&pause_owner, true, cx));
            window.focus(&cx.focus_handle(), cx);
            assert!(!window.has_pending_keystrokes());
        });

        drop(pause_owner);
        cx.update(|_, _| {});
        cx.run_until_parked();
        cx.executor().advance_clock(crate::PENDING_INPUT_TIMEOUT);
        cx.run_until_parked();

        cx.update(|window, _| assert!(window.pending_input_is_none()));
        assert_eq!(action_count.get(), 0);
        assert_eq!(secondary_action_count.get(), 0);
    }

    #[crate::test]
    fn text_input_hides_cursor_until_mouse_motion(cx: &mut TestAppContext) {
        use crate::{CursorHideMode, point, px};

        let (test, cx) = cx.add_window_view(|_, cx| PendingTextInputTestView::new(cx));
        test.update_in(cx, |test, window, cx| {
            window.focus(&test.focus_handle, cx);
            window.activate_window();
        });
        let mut platform = cx.test_window(cx.window_handle());
        let mut handler = platform.take_input_handler().unwrap();
        handler.replace_and_mark_text_in_range(None, "", None);
        handler.replace_text_in_range(None, "");
        assert!(cx.update(|_, cx| cx.is_cursor_visible()));

        handler.replace_and_mark_text_in_range(None, "ni", Some(2..2));
        platform.set_input_handler(handler);
        assert!(!cx.update(|_, cx| cx.is_cursor_visible()));
        test.update(cx, |test, _| assert_eq!(test.text.take(), "ni"));
        cx.simulate_mouse_move(point(px(10.), px(10.)), None, Modifiers::default());
        assert!(cx.update(|_, cx| cx.is_cursor_visible()));

        let mut handler = platform.take_input_handler().unwrap();
        handler.commit_text_on_pointer_press("ni");
        test.update(cx, |test, _| assert_eq!(test.text.take(), "ni"));
        assert!(cx.update(|_, cx| cx.is_cursor_visible()));
        cx.update(|_, cx| cx.set_cursor_hide_mode(CursorHideMode::OnTyping));
        handler.replace_text_in_range(None, "你");
        platform.set_input_handler(handler);
        assert!(!cx.update(|_, cx| cx.is_cursor_visible()));
        cx.update(|window, cx| {
            window.simulate_mouse_move(point(px(20.), px(20.)), cx);
            assert!(cx.is_cursor_visible());
            cx.set_cursor_hide_mode(CursorHideMode::Never);
        });
        let mut handler = platform.take_input_handler().unwrap();
        handler.replace_and_mark_text_in_range(None, "a", None);
        handler.replace_text_in_range(None, "b");
        platform.set_input_handler(handler);
        assert!(cx.update(|_, cx| cx.is_cursor_visible()));
        test.update(cx, |test, _| assert_eq!(test.text.take(), "你ab"));
    }

    #[crate::test]
    fn test_ime_shortcut_candidates(cx: &mut TestAppContext) {
        let (test, cx) = cx.add_window_view(|_, cx| PendingTextInputTestView::new(cx));
        test.update_in(cx, |test, window, cx| {
            window.focus(&test.focus_handle, cx);
            window.activate_window();
            cx.bind_keys([
                KeyBinding::new("alt-z", TestAction, Some("Terminal")),
                KeyBinding::new("alt-shift-l", TestAction, Some("Terminal")),
                KeyBinding::new("alt-o x", TestAction, Some("Terminal")),
                KeyBinding::new("alt-a", TestAction, Some("Editor")),
                KeyBinding::new("j", TestAction, Some("Terminal")),
            ]);
        });

        let mut platform = cx.test_window(cx.window_handle());
        for (key, character) in [
            ("alt-z", "Ω"),
            ("alt-shift-l", "Ò"),
            ("alt-o", "ø"),
            ("alt-a", "å"),
            ("j", "j"),
        ] {
            let mut keystroke = Keystroke::parse(key).unwrap();
            keystroke.key_char = Some(character.into());
            let mut handler = platform.take_input_handler().unwrap();
            let ime_first = handler.query_prefers_ime_for_keystroke(&keystroke);
            if ime_first {
                handler.replace_text_in_range(None, character);
            }
            platform.set_input_handler(handler);
            if !ime_first {
                assert!(
                    platform.simulate_input(PlatformInput::KeyDown(KeyDownEvent {
                        keystroke,
                        is_held: false,
                        prefer_character_input: false,
                    }))
                );
            }
        }
        test.update(cx, |test, _| {
            // The platform selected all five candidates, including the unmodified `j`.
            assert_eq!(test.action_count.get(), 3);
            assert_eq!(test.text.borrow().as_str(), "øå");
        });
    }

    #[crate::test]
    fn test_input_handler_pending(cx: &mut TestAppContext) {
        cx.update(|cx| {
            cx.bind_keys([KeyBinding::new("ctrl-b", TestAction, Some("Terminal"))]);
            cx.bind_keys([KeyBinding::new("ctrl-b h", TestAction, Some("Terminal"))]);
            cx.bind_keys([KeyBinding::new("ctrl-x k", TestAction, Some("Terminal"))]);
        });
        let (test, cx) = cx.add_window_view(|_, cx| PendingTextInputTestView::new(cx));
        let focus_handle = test.update(cx, |test, _| test.focus_handle.clone());
        cx.update(|window, cx| {
            window.focus(&focus_handle, cx);
            window.activate_window();
        });

        assert_eq!(query_prefers_ime_for_printable_keys(cx), Some(true));
        cx.simulate_keystrokes("ctrl-x");
        cx.update(|window, _| assert!(window.has_pending_keystrokes()));
        assert_eq!(query_prefers_ime_for_printable_keys(cx), Some(false));

        let prefers_ime_after_blur = {
            let mut platform_window = cx.test_window(cx.window_handle());
            let mut input_handler = platform_window.take_input_handler().unwrap();
            cx.update(|window, cx| {
                window.blur(cx);
                assert!(!window.has_pending_keystrokes());
                assert!(window.pending_input_is_none());
            });
            // Until the next paint the platform can still have the old handler.
            // It must not commit an Option character into the field that lost focus.
            let option_key = Keystroke::parse("alt-z->Ω").unwrap();
            assert!(!input_handler.query_prefers_ime_for_keystroke(&option_key));
            let prefers_ime = input_handler.query_prefers_ime_for_printable_keys();
            platform_window.set_input_handler(input_handler);
            prefers_ime
        };
        assert!(prefers_ime_after_blur);
        cx.update(|window, cx| window.focus(&focus_handle, cx));

        cx.simulate_keystrokes("ctrl-x");
        assert_eq!(query_prefers_ime_for_printable_keys(cx), Some(false));
        cx.simulate_keystrokes("k");
        cx.update(|window, _| assert!(!window.has_pending_keystrokes()));
        assert_eq!(query_prefers_ime_for_printable_keys(cx), Some(true));
        test.update(cx, |test, _| {
            assert_eq!(test.action_count.get(), 1);
            assert_eq!(test.text.borrow().as_str(), "");
        });

        cx.simulate_keystrokes("ctrl-b [");
        test.update(cx, |test, _| assert_eq!(test.text.borrow().as_str(), "["))
    }
}
