//! Sealed supertraits of the number contract.
//!
//! The traits are `pub` inside a private module: other crates can neither name nor
//! implement them, and their hooks take a [`Token`] only this crate can build.

use scioxide_core::RealScalar;

/// Proof that a hook is called from inside the crate.
#[derive(Debug, Clone, Copy)]
pub struct Token(pub(crate) ());

/// Names the IEEE scalar of a number type without a type parameter.
pub trait Value {
    /// The IEEE scalar.
    type Elem: RealScalar;
}

/// Evaluates a unary rule once on the innermost scalar or lane pack.
pub trait Rule<S: RealScalar> {
    fn evaluate<const W: usize>(&mut self, x: [S; W]) -> [[S; W]; 3];

    #[inline]
    fn value<const W: usize>(&mut self, x: [S; W]) -> [S; W] {
        self.evaluate(x)[0]
    }
}

impl<S: RealScalar, F: FnMut(S) -> [S; 3]> Rule<S> for F {
    #[inline]
    fn evaluate<const W: usize>(&mut self, x: [S; W]) -> [[S; W]; 3] {
        let rules = x.map(self);
        core::array::from_fn(|order| crate::arrays::build(S::ZERO, |lane| rules[lane][order]))
    }
}

/// Per-type hooks of [`Real::map_scalar`](crate::Real::map_scalar) and
/// [`Real::gather`](crate::Real::gather).
pub trait Map<S: RealScalar>: Sized {
    /// Applies the chain rule after the caller has established equal lengths.
    fn combine_matched(
        _: Token,
        arguments: &[Self],
        value: Self::Primal,
        partials: &[Self::Primal],
    ) -> Self
    where
        Self: crate::Real<S>;

    /// Applies just the value rule at the outermost level.
    #[inline]
    fn map_rule(token: Token, x: Self, rule: &mut impl Rule<S>) -> Self {
        let [value, _, _] = Self::map_all(token, x, rule);
        value
    }
    /// Returns `[f(x), f′(x), f″(x)]` evaluated in `Self` arithmetic from the scalar
    /// rule `[f, f′, f″]`; components above total order two are NaN.
    fn map_all(token: Token, x: Self, rule: &mut impl Rule<S>) -> [Self; 3];

    /// Builds the value whose lane `k` is lane `k` of `project(&table[index(k)])`.
    fn select_lanes<T, P: Fn(&T) -> Self, I: FnMut(usize) -> usize>(
        token: Token,
        table: &[T],
        project: &P,
        index: &mut I,
    ) -> Self;
}

/// Transposes scalar rules into fixed-width base values.
pub trait Collect<S: RealScalar>: Sized {
    fn collect_lanes<const N: usize, E>(
        token: Token,
        rule: impl FnMut(usize) -> Result<crate::SecondOrder<S, N>, E>,
    ) -> Result<crate::SecondOrder<Self, N>, E>;
}

/// Lifts an evaluated second-order rule through the derivative levels.
pub trait Second<S: RealScalar>: Sized {
    fn lift_many<const N: usize>(
        token: Token,
        args: [Self; N],
        local: crate::SecondOrder<Self::Base, N>,
        depth: usize,
    ) -> crate::SecondOrder<Self, N>
    where
        Self: crate::Real<S>;
}

/// Componentwise and lane-weighted reductions.
pub trait Reduce<S: RealScalar>: Sized {
    /// Returns a running sum and its separate rounding residual.
    fn two_sum(token: Token, a: Self, b: Self) -> (Self, Self);
    /// Lifts a selected value with the given lane weights.
    fn extreme<I: Iterator<Item = (Self, Self::Base)> + Clone>(
        _: Token,
        _: I,
        value: Self::Base,
    ) -> Self
    where
        Self: crate::Real<S>,
    {
        Self::passive(value)
    }
}

/// Lane access of a mask.
pub trait MaskLanes {
    /// Returns the number of lanes that hold.
    fn count(self) -> u64;
    /// Returns the number of lanes among the first `lanes` that hold.
    fn count_first(self, lanes: usize) -> u64;
}

/// Per-type rules of [`dot`](crate::dot) and [`solve_into`](crate::solve_into).
pub trait Linear<S: RealScalar>: Sized {
    /// Divides each coefficient by a fixed pivot. A reciprocal may overflow
    /// even when every quotient is finite.
    #[inline]
    fn div_passive(self, _: Token, pivot: Self::Base) -> Self
    where
        Self: crate::Real<S>,
    {
        self / Self::passive(pivot)
    }

    /// Returns `Σₖ aₖ·bₖ` over `pairs`, in order; one statement on a tape.
    fn dot<I: Iterator<Item = (Self, Self)> + Clone>(token: Token, pairs: I) -> Self
    where
        Self: crate::Real<S>,
    {
        let _ = token;
        // From −0 so that a sum of −0 products keeps its sign; an empty sum is +0.
        if pairs.clone().next().is_none() {
            return Self::zero();
        }
        pairs.fold(Self::constant(S::NEG_ZERO), |sum, (a, b)| sum + a * b)
    }

    /// Solves `A·X = B` (or `Aᵀ·X = B`) in place in `rhs` with the factorization
    /// of the base values of `matrix`, applying it to every derivative component.
    fn solve_factored(
        token: Token,
        factor: &crate::structured::Factor<S>,
        matrix: &[Self],
        rhs: &mut [Self],
        transpose: bool,
    ) -> Result<(), scioxide_core::SciOxideError>;

    /// Solves `A·X = B` for an `order × order` matrix and `columns` right-hand
    /// sides into `out`.
    fn solve(
        token: Token,
        matrix: &[Self],
        rhs: &[Self],
        out: &mut [Self],
        order: usize,
    ) -> Result<(), scioxide_core::SciOxideError>
    where
        Self: crate::Real<S>,
    {
        let factor = crate::structured::Factor::new(matrix, order)?;
        // Solve in scratch so that `out` is unchanged when a later step fails.
        let mut x =
            scioxide_core::backend::try_copy_slice(rhs, scioxide_core::quantity!("solve_scratch"))?;
        Self::solve_factored(token, &factor, matrix, &mut x, false)?;
        out.copy_from_slice(&x);
        Ok(())
    }
}

/// Per-type rule of [`checkpointed_loop`](crate::checkpointed_loop): every type but
/// tape variables runs the plain loop.
pub trait Loop<S: RealScalar>: Sized {
    /// Runs `steps` steps of `body` on `state`.
    fn run_loop<B: crate::LoopBody<S> + Send + Sync + 'static>(
        token: Token,
        body: &alloc::sync::Arc<B>,
        steps: usize,
        state: &mut [Self],
        parameters: &[Self],
        schedule: &crate::CheckpointSchedule,
    ) -> Result<(), scioxide_core::SciOxideError>
    where
        Self: crate::Real<S>,
    {
        let _ = (token, schedule);
        if steps == 0 {
            return Ok(());
        }
        let mut staged = scioxide_core::backend::try_copy_slice(
            state,
            scioxide_core::quantity!("loop_scratch"),
        )?;
        (0..steps).try_for_each(|index| body.step(index, &mut staged, parameters))?;
        state.copy_from_slice(&staged);
        Ok(())
    }
}
