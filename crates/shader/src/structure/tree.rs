//! The per-thread graph as a tree of blocks, loops and ifs (Ramsey, "Beyond Relooper", 2022:
//! the dominator tree gives the nesting; a node with two or more forward predecessors is
//! reached by leaving a block that ends just before it; a back edge continues the loop its
//! target heads). An irreducible graph is refused by name.

use super::thread::{Act, Cond, Exit, Graph};

/// An if's test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Test {
    /// This thread's own bit (exec after an exec write; vcc or scc at a branch).
    Lane(Cond),
    /// A wave-uniform branch on data: `code[.0]` jumps.
    Uniform(usize),
    /// The wave's answer: does any thread present have the bit set (WaveActiveAnyTrue).
    Wave(Cond),
}

#[derive(Clone, Debug)]
pub enum Node {
    /// Instructions run in order: (index into the decoded code, whether the thread is active
    /// there: on, off, or its `act` bit at run time).
    Code(Vec<(usize, Act)>),
    If { test: Test, then: Vec<Node>, els: Vec<Node> },
    /// A block: `Break(n)` to it leaves it.
    Block(Vec<Node>),
    /// A loop: `Continue(n)` to it runs the body again; falling off the end leaves it.
    Loop(Vec<Node>),
    /// Leave the n-th enclosing Block or Loop frame (0 = innermost); it must be a Block.
    Break(u32),
    /// Go to the head of the n-th enclosing frame; it must be a Loop.
    Continue(u32),
    /// The thread ends (s_endpgm).
    End,
}

#[derive(Clone, Copy, PartialEq)]
enum Frame {
    BlockFollowedBy(usize),
    LoopHeadedBy(usize),
}

struct S<'a> {
    g: &'a Graph,
    rpo: Vec<usize>,
    idom: Vec<usize>,
    children: Vec<Vec<usize>>,
    merge: Vec<bool>,
    header: Vec<bool>,
    /// For a loop exit placed after its loop: that loop's header.
    exit_of: Vec<Option<usize>>,
}

fn succ(g: &Graph, n: usize) -> Vec<usize> {
    match &g.nodes[n].exit {
        Exit::Goto(t) => vec![*t],
        Exit::Lane { on, off, .. } => vec![*on, *off],
        Exit::Uniform { taken, not, .. } => vec![*taken, *not],
        Exit::Wave { on, off, .. } => vec![*on, *off],
        Exit::End => vec![],
    }
}

/// The tree, or the graph nodes of a cycle with more than one entry (an irreducible part).
pub fn structure(g: &Graph) -> Result<Vec<Node>, Vec<usize>> {
    let n = g.nodes.len();
    // Reverse postorder from the entry (node 0).
    let mut order = Vec::new();
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((v, i)) = stack.pop() {
        let s = succ(g, v);
        if i < s.len() {
            stack.push((v, i + 1));
            if !seen[s[i]] {
                seen[s[i]] = true;
                stack.push((s[i], 0));
            }
        } else {
            order.push(v);
        }
    }
    order.reverse();
    let mut rpo = vec![usize::MAX; n];
    for (k, &v) in order.iter().enumerate() {
        rpo[v] = k;
    }
    // Dominators (Cooper, Harvey, Kennedy).
    let mut preds = vec![Vec::new(); n];
    for &v in &order {
        for s in succ(g, v) {
            preds[s].push(v);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &v in order.iter().skip(1) {
            let mut new = usize::MAX;
            for &p in &preds[v] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new = if new == usize::MAX { p } else { intersect(&idom, &rpo, p, new) };
            }
            if new != idom[v] {
                idom[v] = new;
                changed = true;
            }
        }
    }
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = idom[b];
    };
    let mut merge = vec![false; n];
    let mut header = vec![false; n];
    for &v in &order {
        let forward = preds[v].iter().filter(|&&p| rpo[p] < rpo[v]).count();
        merge[v] = forward >= 2;
        for &p in &preds[v] {
            if rpo[p] >= rpo[v] {
                if !dominates(v, p) {
                    if std::env::var_os("STRUCTURE_DEBUG").is_some() {
                        let first = |n: usize| g.nodes[n].insts.first().map(|x| x.0).unwrap_or(usize::MAX);
                        eprintln!("irreducible: edge node {p} (inst {}, act {:?}) -> node {v} (inst {}, act {:?})", first(p), g.nodes[p].act, first(v), g.nodes[v].act);
                    }
                    // The cycle: what v reaches that also reaches p.
                    let mut fwd = vec![false; n];
                    let mut stack = vec![v];
                    while let Some(x) = stack.pop() {
                        if !std::mem::replace(&mut fwd[x], true) {
                            stack.extend(succ(g, x));
                        }
                    }
                    let mut back = vec![false; n];
                    let mut stack = vec![p];
                    while let Some(x) = stack.pop() {
                        if !std::mem::replace(&mut back[x], true) {
                            stack.extend(preds[x].iter().copied());
                        }
                    }
                    return Err((0..n).filter(|&x| fwd[x] && back[x]).collect());
                }
                header[v] = true;
            }
        }
    }
    // Loop exits go after their loop, not nested in it (so a loop and what precedes it form
    // one run of siblings): each node outside the natural loop whose immediate dominator is
    // inside it becomes a follow block placed at the outermost loop it leaves.
    let mut exit_of: Vec<Option<usize>> = vec![None; n];
    let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &v in order.iter().skip(1) {
        dom_children[idom[v]].push(v);
    }
    // in_body[x] == h: x is in h's natural loop (one stamp array for every loop: the work is
    // the loops' sizes, not loops times the program).
    let mut in_body = vec![usize::MAX; n];
    for &h in order.iter().filter(|&&h| header[h]) {
        let mut body = vec![h];
        in_body[h] = h;
        let mut stack: Vec<usize> = preds[h].iter().copied().filter(|&p| rpo[p] >= rpo[h]).collect();
        while let Some(x) = stack.pop() {
            if in_body[x] != h {
                in_body[x] = h;
                body.push(x);
                stack.extend(preds[x].iter().copied());
            }
        }
        for &x in &body {
            for &v in &dom_children[x] {
                // Outside the loop with its immediate dominator inside: entered only from the
                // loop (an exit, or where exits meet). Headers come in reverse postorder, so
                // the outermost loop is seen first.
                if in_body[v] != h && exit_of[v].is_none() {
                    exit_of[v] = Some(h);
                    merge[v] = true;
                }
            }
        }
    }
    let mut children = vec![Vec::new(); n];
    for &v in order.iter().skip(1) {
        children[exit_of[v].unwrap_or(idom[v])].push(v);
    }
    let s = S { g, rpo, idom, children, merge, header, exit_of };
    let _ = &s.idom;
    let mut ctx = Vec::new();
    Ok(s.tree(0, &mut ctx))
}

fn intersect(idom: &[usize], rpo: &[usize], mut a: usize, mut b: usize) -> usize {
    while a != b {
        while rpo[a] > rpo[b] {
            a = idom[a];
        }
        while rpo[b] > rpo[a] {
            b = idom[b];
        }
    }
    a
}

impl S<'_> {
    fn tree(&self, x: usize, ctx: &mut Vec<Frame>) -> Vec<Node> {
        let mut ys: Vec<usize> = self.children[x].iter().copied().filter(|&c| self.merge[c]).collect();
        // Outermost block first: the merge child reached last.
        ys.sort_by_key(|&y| std::cmp::Reverse(self.rpo[y]));
        if self.header[x] {
            let (outs, ins): (Vec<usize>, Vec<usize>) = ys.into_iter().partition(|&y| self.exit_of[y] == Some(x));
            self.looped(x, &outs, &ins, ctx)
        } else {
            self.within(x, &ys, ctx)
        }
    }

    /// The loop headed by x inside the follow blocks of its exits.
    fn looped(&self, x: usize, outs: &[usize], ins: &[usize], ctx: &mut Vec<Frame>) -> Vec<Node> {
        if let Some((&y, rest)) = outs.split_first() {
            ctx.push(Frame::BlockFollowedBy(y));
            let inner = self.looped(x, rest, ins, ctx);
            ctx.pop();
            let mut v = vec![Node::Block(inner)];
            v.extend(self.tree(y, ctx));
            return v;
        }
        ctx.push(Frame::LoopHeadedBy(x));
        let body = self.within(x, ins, ctx);
        ctx.pop();
        vec![Node::Loop(body)]
    }

    fn within(&self, x: usize, ys: &[usize], ctx: &mut Vec<Frame>) -> Vec<Node> {
        if let Some((&y, rest)) = ys.split_first() {
            ctx.push(Frame::BlockFollowedBy(y));
            let inner = self.within(x, rest, ctx);
            ctx.pop();
            let mut v = vec![Node::Block(inner)];
            v.extend(self.tree(y, ctx));
            return v;
        }
        let node = &self.g.nodes[x];
        let mut v = Vec::new();
        if !node.insts.is_empty() {
            v.push(Node::Code(node.insts.clone()));
        }
        match &node.exit {
            Exit::End => v.push(Node::End),
            Exit::Goto(t) => v.extend(self.branch(x, *t, ctx)),
            Exit::Lane { cond, on, off } => v.push(Node::If { test: Test::Lane(*cond), then: self.branch(x, *on, ctx), els: self.branch(x, *off, ctx) }),
            Exit::Wave { cond, on, off } => v.push(Node::If { test: Test::Wave(*cond), then: self.branch(x, *on, ctx), els: self.branch(x, *off, ctx) }),
            Exit::Uniform { branch, taken, not } => v.push(Node::If { test: Test::Uniform(*branch), then: self.branch(x, *taken, ctx), els: self.branch(x, *not, ctx) }),
        }
        v
    }

    fn branch(&self, from: usize, to: usize, ctx: &mut Vec<Frame>) -> Vec<Node> {
        let depth = |f: Frame| ctx.iter().rev().position(|&c| c == f).expect("a branch target in scope") as u32;
        if self.rpo[to] <= self.rpo[from] {
            vec![Node::Continue(depth(Frame::LoopHeadedBy(to)))]
        } else if self.merge[to] {
            vec![Node::Break(depth(Frame::BlockFollowedBy(to)))]
        } else {
            self.tree(to, ctx)
        }
    }
}
