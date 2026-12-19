import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm  # 确保导入fm


def setup_plotting():
    """设置兼容所有matplotlib版本的绘图样式"""
    try:
        sns.set_theme(style="whitegrid")
        print("已设置seaborn whitegrid主题")
    except Exception as e:
        print(f"设置seaborn主题失败: {e}. 使用matplotlib默认设置")

    # 获取系统所有可用字体
    system_fonts = set(f.name for f in fm.fontManager.ttflist)

    # 创建优先级字体列表（含备选方案）
    preferred_fonts = [
        'Microsoft YaHei',  # Windows
        'SimHei',  # Windows
        'STHeiti',  # macOS
        'WenQuanYi Micro Hei',  # Linux
        'Arial Unicode MS',
        'DejaVu Sans'
    ]

    # 选择第一个可用的字体
    selected_font = next((f for f in preferred_fonts if f in system_fonts), 'DejaVu Sans')

    # 设置字体
    plt.rcParams['font.family'] = selected_font
    plt.rcParams['axes.unicode_minus'] = False

    # 设置基础样式
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['grid.color'] = '#DDDDDD'
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['grid.alpha'] = 0.5

    print(f"中文显示设置完成，使用字体: {selected_font}")