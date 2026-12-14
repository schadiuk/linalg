#pragma once

#include <complex>
#include <cmath>
#include <type_traits>
#include <concepts>
#include <random>

namespace linalg {
    /// @brief Default scalar type for matrices, using complex double for generality.
    using DefaultScalar = std::complex<double>;

    /// @brief Enumeration for matrix storage layout.
    enum class Layout { RowMajor, ColMajor };

    /// @brief Concept for scalar types: arithmetic types or complex float/double.
    template<typename T>
    concept Scalar = std::is_arithmetic_v<T> || std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>;

    namespace detail {
        /// @brief Trait: `std::complex<U>` of any value type.
        template<typename T> struct is_std_complex : std::false_type {};
        template<typename U> struct is_std_complex<std::complex<U>> : std::true_type {};
        template<typename T> inline constexpr bool is_std_complex_v = is_std_complex<std::remove_cvref_t<T>>::value;

        /// @brief Product of an expression element and a scalar coefficient, tolerant of mixed real/complex types
        /// (`complex<float> * double`, `int * complex<double>`, ... have no `std::operator*`).
        template<typename V, typename S>
        inline auto scalar_mul(const V& v, const S& s) {
            if constexpr (is_std_complex_v<V> && !is_std_complex_v<S>) return v * static_cast<typename V::value_type>(s);
            else if constexpr (!is_std_complex_v<V> && is_std_complex_v<S>) return static_cast<S>(v) * s;
            else return v * s;
        };

        /// @brief Quotient `s / v` with the same tolerance as `scalar_mul`.
        template<typename S, typename V>
        inline auto scalar_div(const S& s, const V& v) {
            if constexpr (is_std_complex_v<V> && !is_std_complex_v<S>) return static_cast<V>(static_cast<typename V::value_type>(s)) / v;
            else if constexpr (!is_std_complex_v<V> && is_std_complex_v<S>) return s / static_cast<S>(v);
            else return s / v;
        };

        /// @brief Type in which `1 / s` is formed for division-by-scalar nodes (integers divide in `double`, not in `int`).
        template<typename S>
        using inverse_type_t = std::conditional_t<std::is_integral_v<S>, double, S>;
    };

    /// @brief Conjugate helper function.
    /// @param z Real or complex scalar.
    /// @return Complex conjugate of `z` (identity for real types).
    /// @note Constrained to scalars: an unconstrained `const T&` overload is an exact match for expression
    /// arguments and silently beats the `VecExpr`/`MatExpr` overloads (which need a derived-to-base conversion).
    template<typename T> requires (std::is_arithmetic_v<T> || detail::is_std_complex_v<T>)
    T conj(const T& z) {
        if constexpr (detail::is_std_complex_v<T>) return std::conj(z);
        else return z;
    };

    /// @brief Generator of random scalars of type `T`.
	/// @return A complex number with real and imaginary parts distributed uniformly on [-1, 1).
    template<typename T>
    T randomScalar() {
	    thread_local static std::random_device rd;
	    thread_local static std::mt19937 gen(rd());
	    thread_local static std::uniform_real_distribution<double> dis(-1., 1.);
	    if constexpr (std::is_same_v<T, std::complex<double>>) {
		    return T(dis(gen), dis(gen));
	    }
	    else if constexpr (std::is_same_v<T, std::complex<float>>) {
		    return T(static_cast<float>(dis(gen)), static_cast<float>(dis(gen)));
	    }
	    else {
		    return static_cast<T>(dis(gen));
	    };
    };

    template<typename T, bool Mutable> class VectorView;
	template<typename T, Layout L, bool Trans, bool Conj, bool Mutable> class MatrixView;
	template<typename U> struct MatExpr;
	template<typename U> struct VecExpr;
};