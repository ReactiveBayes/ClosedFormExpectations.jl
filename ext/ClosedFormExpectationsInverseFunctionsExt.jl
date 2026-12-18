module ClosedFormExpectationsInverseFunctionsExt

using ClosedFormExpectations: PiecewiseLinear, is_strictly_monotone, pwl_inverse
using InverseFunctions: InverseFunctions, NoInverse

function InverseFunctions.inverse(f::PiecewiseLinear)
    return is_strictly_monotone(f) ? pwl_inverse(f) : NoInverse(f)
end

end
