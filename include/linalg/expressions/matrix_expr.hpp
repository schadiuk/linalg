#pragma once

#include <linalg/storage/matrix.hpp>
#include <linalg/storage/matrix_view.hpp>
#include <linalg/core/hints.hpp>
#include <linalg/core/error.hpp>
#include <linalg/expressions/expr_base.hpp>

namespace linalg {
    /// @brief Matrix reference class. Alongside with MatExpr provides CRTP-induced infrastructure for lazy evaluation.
    /// @tparam T Scalar element type.
    /// @tparam L Layout.
    template<typename T, Layout L>
    struct MatRef : MatExpr<MatRef<T, L>> {
	    /// @brief Internal `Matrix` object reference.
	    const Matrix<T, L>& mat;

        /// @brief Elementwise-classification opt-in.
        /// @note If element (i,j) depends only on the same cell of `mat`, `depends_on`-triggered aliasing never needs a temp buffer for this leaf.
        static constexpr bool is_elementwise = true;
        static constexpr bool has_terminal = false;

	    /// @brief Constructor.
	    /// @param m The reference to be assigned.
	    explicit MatRef(const Matrix<T, L>& m) noexcept : mat(m) {};

	    size_t rows() const noexcept { return mat.rows(); };
	    size_t cols() const noexcept { return mat.cols(); };
        size_t stride() const noexcept { return mat.stride(); };

        LINALG_INLINE
	    /// @brief Element indexation.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Element with given indices `A(i, j)` if such is legal, undefined otherwise.
        /// @note Delegates to `Matrix` class operator. 
	    T operator()(size_t i, size_t j) const { return mat(i, j); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
	    bool depends_on(const void* p, size_t bytes) const noexcept { return mat.depends_on(p, bytes); };
    };

    /// @brief Structure that ensures view support. 
    /// @tparam T Scalar element type.
    /// @tparam L Layout.
    /// @tparam Trans Transposition flag.
	/// @tparam Conj Conjugation flag.
	/// @tparam Mutable Mutability flag. 
    template<typename T, Layout L, bool Trans, bool Conj, bool Mutable = false> 
    struct MatViewExpr : MatExpr<MatViewExpr<T, L, Trans, Conj, Mutable>> { // Mutable = true preserves write-back capability when the wrapper is used as an assignment target
        /// @brief Storage of the view (by value).
        MatrixView<T, L, Trans, Conj, Mutable> view;

        static constexpr bool is_elementwise = false;
        static constexpr bool has_terminal = false;

        /// @brief Constructor from a `MatrixView` object.
        /// @param v The view.
        explicit MatViewExpr(const MatrixView<T, L, Trans, Conj, Mutable>& v) : view(v) {};

        /// @brief Conversion operator.
        /// @note  Implicit conversion to non-owning view, with mutable -> const allowed.
        operator MatViewExpr<T, L, Trans, Conj, false>() const requires Mutable {
            return MatViewExpr<T, L, Trans, Conj, false>(view);
        };
        
        size_t rows() const { return view.rows(); };
        size_t cols() const { return view.cols(); };
        size_t stride() const { return view.stride(); };

		/// @brief Unchecked, read-only, element indexation.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Element with given indices `A(i, j)`.
        LINALG_INLINE
        T operator()(size_t i, size_t j) const { return view(i, j); };
 
		/// @brief Write access.
        /// @param i Row index.
        /// @param j Column index. 
		/// @return Element with given indices `A(i, j)`.
		/// @note  Works only for mutable, non-conjugate views.
        T& operator()(size_t i, size_t j) requires (Mutable && !Conj) { return view(i, j); };

        /// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return view.depends_on(p, bytes); };
    };

    /// @brief Matrix addition expression.
    /// @tparam E1 Left operand type (that of `e1`).
    /// @tparam E2 Right operand type (that of `e2`).
    template<typename E1, typename E2>
    struct MatAddExpr : MatExpr<MatAddExpr<E1, E2>> {
        detail::operand_t<E1> e1;
        detail::operand_t<E2> e2;

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E1> && detail::expr_is_elementwise_v<E2>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E1> || detail::expr_has_terminal_v<E2>;

        MatAddExpr(const E1& a, const E2& b) : e1(a), e2(b) { BOUNDS_CHECK(e1.rows() == e2.rows() && e1.cols() == e2.cols()); };

        size_t rows() const { return e1.rows(); };
        size_t cols() const { return e1.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Sum at the given indices: `e1(i, j) + e2(i, j)`.
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return e1(i, j) + e2(i, j); };

        /// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return e1.depends_on(p, bytes) || e2.depends_on(p, bytes); };
    };

    /// @brief Matrix subtraction expression.
    /// @tparam E1 Left operand type (that of `e1`).
    /// @tparam E2 Right operand type (that of `e2`).
    template<typename E1, typename E2>
    struct MatSubExpr : MatExpr<MatSubExpr<E1, E2>> {
        detail::operand_t<E1> e1;
        detail::operand_t<E2> e2;
 
        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E1> && detail::expr_is_elementwise_v<E2>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E1> || detail::expr_has_terminal_v<E2>;
 
        MatSubExpr(const E1& a, const E2& b) : e1(a), e2(b) { BOUNDS_CHECK(e1.rows() == e2.rows() && e1.cols() == e2.cols()); };

        size_t rows() const { return e1.rows(); };
        size_t cols() const { return e1.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Difference at the given indices: `e1(i, j) - e2(i, j)`.
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return e1(i, j) - e2(i, j); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return e1.depends_on(p, bytes) || e2.depends_on(p, bytes); };
    };
 
    /// @brief Expression for elementwise (Hadamard) product of matrices.
    /// @tparam E1 Left operand type (that of `e1`).
    /// @tparam E2 Right operand type (that of `e2`).
    /// @note It is NOT generated by operator*.
    template<typename E1, typename E2>
    struct MatMulExpr : MatExpr<MatMulExpr<E1, E2>> {
        detail::operand_t<E1> e1;
        detail::operand_t<E2> e2;

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E1> && detail::expr_is_elementwise_v<E2>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E1> || detail::expr_has_terminal_v<E2>;

        MatMulExpr(const E1& a, const E2& b) : e1(a), e2(b) { BOUNDS_CHECK(e1.rows() == e2.rows() && e1.cols() == e2.cols()); };

        size_t rows() const { return e1.rows(); };
        size_t cols() const { return e1.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Product at the given indices: `e1(i, j) * e2(i, j)`.
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return e1(i, j) * e2(i, j); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return e1.depends_on(p, bytes) || e2.depends_on(p, bytes); };
    };
 
    /// @brief Expression denoting matrix multiplication by a scalar value.
    /// @tparam T Scalar type.
    /// @tparam E Matrix operand type.
    template<typename T, typename E>
    struct ScMatMulExpr : MatExpr<ScMatMulExpr<T, E>> {
        T scalar;
        detail::operand_t<E> expr;

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E>;

        ScMatMulExpr(T s, const E& e) : scalar(s), expr(e) {};

        size_t rows() const { return expr.rows(); };
        size_t cols() const { return expr.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Product at the given indices: `expr(i, j) * scalar`
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return detail::scalar_mul(expr(i, j), scalar); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return expr.depends_on(p, bytes); };
    };

    /// @brief Expression for product of matrices.
    /// @tparam E1 Left operand type (that of `e1`).
    /// @tparam E2 Right operand type (that of `e2`).
    template<typename E1, typename E2>
    struct GemmExpr : MatExpr<GemmExpr<E1, E2>> {
        detail::operand_t<E1> a;
        detail::operand_t<E2> b;

        // NOT elementwise: cell (i,j) reduces over an entire row of `a` and column of `b`.
        static constexpr bool is_elementwise = false;
        static constexpr bool has_terminal = true;

        GemmExpr(const E1& a0, const E2& b0) : a(a0), b(b0) { BOUNDS_CHECK(a.cols() == b.rows()); };

        size_t rows() const { return a.rows(); };
        size_t cols() const { return b.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Product result at the given indices. 
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const {
            using Type = decltype(a(i, 0)* b(0, j));
            Type sum = Type(0);
            for (size_t k = 0; k < a.cols(); ++k) { sum += a(i, k) * b(k, j); };
            return sum;
        };
 
		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return a.depends_on(p, bytes) || b.depends_on(p, bytes); };
    };

    template<typename E1, typename E2>
    auto operator+(const MatExpr<E1>& a, const MatExpr<E2>& b) {
        return MatAddExpr<E1, E2>(a.self(), b.self());
    };

    template<typename E1, typename E2>
    auto operator-(const MatExpr<E1>& a, const MatExpr<E2>& b) {
        return MatSubExpr<E1, E2>(a.self(), b.self());
    };

    template<typename E1, typename E2>
    auto operator*(const MatExpr<E1>& a, const MatExpr<E2>& b) {
        return GemmExpr<E1, E2>(a.self(), b.self());
    };

    template<typename T, typename E> requires Scalar<T>
    auto operator*(const MatExpr<E>& e, T s) {
        return ScMatMulExpr<T, E>(s, e.self());
    };

    template<typename T, typename E> requires Scalar<T>
    auto operator*(T s, const MatExpr<E>& e) {
        return ScMatMulExpr<T, E>(s, e.self());
    };

    /// @brief Expression for elementwise (Hadamard) quotient of matrices.
    /// @tparam E1 Left operand type (that of `e1`).
    /// @tparam E2 Right operand type (that of `e2`).
    template<typename E1, typename E2>
    struct MatDivExpr : MatExpr<MatDivExpr<E1, E2>> {
        detail::operand_t<E1> e1;
        detail::operand_t<E2> e2;

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E1> && detail::expr_is_elementwise_v<E2>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E1> || detail::expr_has_terminal_v<E2>;

        MatDivExpr(const E1& a, const E2& b) : e1(a), e2(b) { BOUNDS_CHECK(e1.rows() == e2.rows() && e1.cols() == e2.cols()); };

        size_t rows() const { return e1.rows(); };
        size_t cols() const { return e1.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Quotient at the given indices: `e1(i, j) / e2(i, j)`.
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return e1(i, j) / e2(i, j); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return e1.depends_on(p, bytes) || e2.depends_on(p, bytes); };
    };

    /// @brief Convenience function for Hadamard product.
    /// @param a Left operand.
    /// @param b Right operand.
    /// @return Corresponding `MatMulExpr`.
    template<typename E1, typename E2>
    auto elementwise_multiply(const MatExpr<E1>& a, const MatExpr<E2>& b) {
        return MatMulExpr<E1, E2>(a.self(), b.self());
    };

    /// @brief Convenience function for Hadamard quotient.
    /// @param a Left operand.
    /// @param b Right operand.
    /// @return Corresponding `MatDivExpr`.
    template<typename E1, typename E2>
    auto elementwise_divide(const MatExpr<E1>& a, const MatExpr<E2>& b) {
        return MatDivExpr<E1, E2>(a.self(), b.self());
    };

    /// @brief Expression denoting elementwise scalar-matrix quotient.
    /// @tparam S Scalar type.
    /// @tparam E Matrix operand type
    template<typename S, typename E> requires Scalar<S>
    struct ScMatDivLeft : MatExpr<ScMatDivLeft<S, E>> {
        S scalar;
        detail::operand_t<E> expr;

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E>;

        ScMatDivLeft(S s, const E& e) : scalar(s), expr(e) {};

        size_t rows() const { return expr.rows(); };
        size_t cols() const { return expr.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Product at the given indices: `scalar / expr(i, j)`
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return detail::scalar_div(scalar, expr(i, j)); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.
        bool depends_on(const void* p, size_t bytes) const { return expr.depends_on(p, bytes); };
    };

    template<typename S, typename E> requires Scalar<S>
    auto operator/(S s, const MatExpr<E>& e) {
        return ScMatDivLeft<S, E>(s, e.self());
    };

    template<typename S, typename E> requires Scalar<S>
    auto operator/(const MatExpr<E>& e, S s) {
        using Inv = detail::inverse_type_t<S>;
        return ScMatMulExpr<Inv, E>(Inv(1) / static_cast<Inv>(s), e.self());
    };

    /// @brief Unary expression for applying elementwise operations/functions on matrices.
    /// @tparam F The `func` function type.
    /// @tparam E The matrix expression type.
    template<typename F, typename E>
    struct UnaryMatExpr : MatExpr<UnaryMatExpr<F, E>> {
        F func;
        detail::operand_t<E> expr;

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E>;

        UnaryMatExpr(F f, const E& e) : func(f), expr(e) {};

        size_t rows() const { return expr.rows(); };
        size_t cols() const { return expr.cols(); };

        /// @brief Element indexation of the expression.
        /// @param i Row index.
        /// @param j Column index.
        /// @return Result at the given indices: `func(expr(i, j))`.
        LINALG_INLINE
        auto operator()(size_t i, size_t j) const { return func(expr(i, j)); };

		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.        
        bool depends_on(const void* p, size_t bytes) const { return expr.depends_on(p, bytes); };
    };

    /// @brief Expression for upper-triangular part extraction.
    /// @tparam E Type of the expression.
    template<typename E>
    struct TriuExpr : MatExpr<TriuExpr<E>> {
        detail::operand_t<E> expr;
        int k; //offset

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E>;

        TriuExpr(const E& e, int k_) : expr(e), k(k_) {};

        size_t rows() const { return expr.rows(); };
        size_t cols() const { return expr.cols(); };

        LINALG_INLINE
        auto operator()(size_t i, size_t j) const {
            auto val = expr(i, j);
            using T = std::remove_cv_t<std::remove_reference_t<decltype(val)>>;
            return (static_cast<int>(j) - static_cast<int>(i) >= k) ? val : T(0);
        };
 
		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.        
        bool depends_on(const void* p, size_t n) const { return expr.depends_on(p, n); };
    };

    /// @brief Expression for lower-triangular part extraction.
    /// @tparam E Type of the expression.
    template<typename E>
    struct TrilExpr : MatExpr<TrilExpr<E>> {
        detail::operand_t<E> expr; 
        int k; // offset

        static constexpr bool is_elementwise = detail::expr_is_elementwise_v<E>;
        static constexpr bool has_terminal = detail::expr_has_terminal_v<E>;

        TrilExpr(const E& e, int k_) : expr(e), k(k_) {};

        size_t rows() const { return expr.rows(); };
        size_t cols() const { return expr.cols(); };

        LINALG_INLINE
        auto operator()(size_t i, size_t j) const {
            auto val = expr(i, j);
            using T = std::remove_cv_t<std::remove_reference_t<decltype(val)>>;
            return (static_cast<int>(j) - static_cast<int>(i) <= k) ? val : T(0);
        };
 
		/// @brief Aliasing detection utility.
		/// @param p Wildcard pointer.
		/// @param bytes 
		/// @return Boolean indicator.        
        bool depends_on(const void* p, size_t n) const { return expr.depends_on(p, n); };
    };

    // expr() wrapper
    template<typename T, Layout L>
    MatRef<T, L> expr(const Matrix<T, L>& mat) { return MatRef<T, L>(mat); };

    // const view -> read-only expression wrapper
    template<typename T, Layout L, bool Trans, bool Conj>
    MatViewExpr<T, L, Trans, Conj, false>
    expr(const MatrixView<T, L, Trans, Conj, false>& view) { return MatViewExpr<T, L, Trans, Conj, false>(view); };

    // Mutable view -> mutable expression wrapper (preserves write-back)
    template<typename T, Layout L, bool Trans, bool Conj>
    MatViewExpr<T, L, Trans, Conj, true>
    expr(MatrixView<T, L, Trans, Conj, true>& view) { return MatViewExpr<T, L, Trans, Conj, true>(view); };

    // const-ref overload for mutable views when only reading is needed
    template<typename T, Layout L, bool Trans, bool Conj>
    MatViewExpr<T, L, Trans, Conj, false>
    expr(const MatrixView<T, L, Trans, Conj, true>& view) {
        return MatViewExpr<T, L, Trans, Conj, false>(MatrixView<T, L, Trans, Conj, false>(view));
    };
};