"""
calculator.py 单元测试 —— 四层沙箱安全计算器
"""

from calculator import safe_calc


class TestSafeCalcNormal:
    """正常运算——四层防护全通过"""

    def test_simple_addition(self):
        assert safe_calc("2 + 3") == "2 + 3 = 5"

    def test_multiplication(self):
        assert safe_calc("4 * 5") == "4 * 5 = 20"

    def test_complex_expression(self):
        result = safe_calc("2 + 3 * 4")
        assert "14" in result

    def test_float_division(self):
        result = safe_calc("10 / 3")
        assert "3.333" in result

    def test_sqrt_function(self):
        result = safe_calc("sqrt(144)")
        assert "12" in result

    def test_sin_function(self):
        result = safe_calc("sin(0)")
        assert "0" in result

    def test_pi_constant(self):
        result = safe_calc("pi * 2")
        assert "6.28" in result

    def test_abs_function(self):
        result = safe_calc("abs(-5)")
        assert "5" in result

    def test_round_function(self):
        result = safe_calc("round(3.7)")
        assert "4" in result

    def test_pow_function(self):
        result = safe_calc("pow(2, 10)")
        assert "1024" in result

    def test_fahrenheit_conversion(self):
        result = safe_calc("35 * 9 / 5 + 32")
        assert "95" in result

    def test_large_multiplication(self):
        result = safe_calc("520 * 1314")
        assert "683280" in result

    def test_negative_numbers(self):
        result = safe_calc("-5 + 10")
        assert "5" in result


class TestSafeCalcEdgeCases:
    """边界情况"""

    def test_empty_expression(self):
        assert "错误：表达式为空" in safe_calc("")

    def test_whitespace_only(self):
        assert "错误：表达式为空" in safe_calc("   ")


class TestSafeCalcSecurity:
    """安全防护——危险操作全部拦截"""

    def test_block_import(self):
        """第 3 层：__import__ 不在白名单"""
        result = safe_calc("__import__('os').system('dir')")
        assert "不允许" in result or "错误" in result

    def test_block_open(self):
        """第 3 层：open 不在白名单"""
        result = safe_calc("open('secret.txt')")
        assert "不允许" in result or "错误" in result

    def test_block_print_statement(self):
        """第 2 层：compile('eval') 拒绝 print 语句"""
        result = safe_calc("print('hello')")
        assert "错误" in result or "语法" in result

    def test_block_exec(self):
        """第 3 层：exec 不在白名单"""
        result = safe_calc("exec('1+1')")
        assert "不允许" in result or "错误" in result

    def test_block_eval_nested(self):
        """第 3 层：eval 不在白名单"""
        result = safe_calc("eval('1+1')")
        assert "不允许" in result or "错误" in result

    def test_division_by_zero_graceful(self):
        """除零应该返回错误信息而不是崩溃"""
        result = safe_calc("1 / 0")
        assert "错误" in result or "division by zero" in result.lower()

    def test_block_huge_exponent(self):
        """指数爆炸：10**10**10 必须被计算量防护拦截"""
        result = safe_calc("10**10**10")
        assert "指数" in result or "嵌套" in result

    def test_block_huge_pow(self):
        """超指数幂运算被拦截"""
        result = safe_calc("2**10000")
        assert "指数过大" in result

    def test_block_huge_factorial(self):
        """超大阶乘参数被拦截"""
        result = safe_calc("factorial(99999)")
        assert "参数过大" in result

    def test_normal_pow_still_works(self):
        """常规幂运算不受影响"""
        result = safe_calc("10**100")
        assert "=" in result and "指数" not in result

    def test_block_math_pow_attr(self):
        """math.pow 大指数（Attribute 形式）必须被拦截"""
        result = safe_calc("math.pow(2, 100000000)")
        assert "错误" in result

    def test_block_math_factorial_attr(self):
        """math.factorial 大参数（Attribute 形式）必须被拦截"""
        result = safe_calc("math.factorial(99999)")
        assert "错误" in result

    def test_reject_dangerous_catches_attribute_funcs(self):
        """AST 预检查层：Attribute 形式的危险函数也要拦（防绕过），安全用法不受影响"""
        from calculator import _reject_dangerous

        assert _reject_dangerous("math.pow(2, 999999)") is not None
        assert _reject_dangerous("math.factorial(99999)") is not None
        assert _reject_dangerous("math.pow(2, 10)") is None
