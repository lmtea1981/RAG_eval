import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, Optional

class Visualizer:
    def __init__(self, style="seaborn-v0_8-darkgrid", colors=None, dpi=300):
        plt.style.use(style)
        if colors is None:
            self.colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]
        else:
            self.colors = colors
        self.dpi = dpi
        
        # 设置支持中文的字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS', 'sans-serif']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    
    def plot_bar(self, evaluation_results: Dict, title="RAGAS评估结果", output_path=None):
        """绘制条形图"""
        metrics = list(evaluation_results.keys())
        values = list(evaluation_results.values())
        
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(metrics, values, color=self.colors[:len(metrics)])
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.2f}', ha='center', va='bottom')
        
        # 设置标题和标签
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_ylabel('分数', fontsize=12)
        ax.set_ylim(0, 1.1)
        
        # 美化
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_radar(self, evaluation_results: Dict, title="RAGAS评估雷达图", output_path=None):
        """绘制雷达图"""
        metrics = list(evaluation_results.keys())
        values = list(evaluation_results.values())
        
        # 雷达图需要闭合，所以复制第一个值到最后
        values.append(values[0])
        
        # 计算角度
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles.append(angles[0])
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        
        # 绘制数据
        ax.plot(angles, values, linewidth=2, linestyle='solid', color=self.colors[0], label='评估结果')
        ax.fill(angles, values, color=self.colors[0], alpha=0.25)
        
        # 设置标签
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=12)
        
        # 设置标题
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        
        # 设置范围
        ax.set_ylim(0, 1)
        
        # 添加网格
        ax.grid(True)
        
        # 添加图例
        ax.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def plot_pie(self, hallucination_count: int, total_sentences: int, title="AI幻想内容占比", output_path=None):
        """绘制饼图，展示AI幻想内容占比"""
        labels = ['准确内容', 'AI幻想内容']
        sizes = [total_sentences - hallucination_count, hallucination_count]
        colors = [self.colors[1], self.colors[2]]
        explode = (0.1, 0)  # 突出显示幻想内容
        
        fig, ax = plt.subplots(figsize=(8, 8))
        wedges, texts, autotexts = ax.pie(
            sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=90
        )
        
        # 设置文本样式
        for text in texts:
            text.set_fontsize(12)
        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.axis('equal')  # 确保饼图是圆形
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        
        return fig
    
    def save_plot(self, fig, output_path: str):
        """保存图形到文件"""
        fig.savefig(output_path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
    
    def plot_evaluation_results(self, evaluation_results: Dict, hallucination_count: int, total_sentences: int, plot_type="bar", output_path=None):
        """根据指定类型绘制评估结果"""
        if plot_type == "bar":
            return self.plot_bar(evaluation_results, output_path=output_path)
        elif plot_type == "radar":
            return self.plot_radar(evaluation_results, output_path=output_path)
        elif plot_type == "pie":
            return self.plot_pie(hallucination_count, total_sentences, output_path=output_path)
        else:
            raise ValueError(f"不支持的图形类型: {plot_type}")