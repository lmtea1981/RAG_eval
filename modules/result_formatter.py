import json
from typing import Dict, List

class ResultFormatter:
    def __init__(self, verbose=False):
        self.verbose = verbose
    
    def format_json(self, results: Dict) -> str:
        """格式化结果为JSON格式"""
        return json.dumps(results, ensure_ascii=False, indent=2)
    
    def format_brief(self, results: Dict) -> str:
        """格式化结果为简洁文本格式"""
        lines = ["=== RAG评估结果 ==="]
        
        # RAGAS评估指标
        ragas_results = results.get("ragas_evaluation", {})
        if ragas_results:
            lines.append(f"忠实度: {ragas_results.get('faithfulness', 0):.2f}")
            lines.append(f"答案相关性: {ragas_results.get('answer_relevancy', 0):.2f}")
            lines.append(f"上下文召回率: {ragas_results.get('context_recall', 0):.2f}")
            lines.append(f"上下文精确率: {ragas_results.get('context_precision', 0):.2f}")
        
        # 内容分析结果
        content_analysis = results.get("content_analysis", {})
        if content_analysis:
            lines.append(f"AI幻想内容: {content_analysis.get('hallucination_count', 0)}处")
            lines.append(f"准确率: {content_analysis.get('accuracy', 0):.2f}")
        
        # 图形路径
        if "plot_path" in results:
            lines.append(f"图形已保存到: {results['plot_path']}")
        
        lines.append("=== 出处分析 ===")
        
        # 出处分析（只显示前5个）
        source_attributions = results.get("source_attributions", [])
        for i, attr in enumerate(source_attributions[:5]):
            text = attr["generated_text"][:50] + "..." if len(attr["generated_text"]) > 50 else attr["generated_text"]
            source = attr["sources"][0]
            lines.append(f"- {text}: 来源 ({source['source_type']}: {source['source_path']})")
        
        if len(source_attributions) > 5:
            lines.append(f"- 还有 {len(source_attributions) - 5} 处出处...")
        
        return "\n".join(lines)
    
    def format_detailed(self, results: Dict) -> str:
        """格式化结果为详细文本格式"""
        lines = ["=== RAG详细评估结果 ===", ""]
        
        # 1. RAGAS评估指标
        lines.append("1. RAGAS评估指标")
        lines.append("-" * 30)
        ragas_results = results.get("ragas_evaluation", {})
        if ragas_results:
            lines.append(f"忠实度: {ragas_results.get('faithfulness', 0):.4f} - 生成内容与源材料的一致性")
            lines.append(f"答案相关性: {ragas_results.get('answer_relevancy', 0):.4f} - 生成内容与问题的相关性")
            lines.append(f"上下文召回率: {ragas_results.get('context_recall', 0):.4f} - 源材料覆盖生成内容的程度")
            lines.append(f"上下文精确率: {ragas_results.get('context_precision', 0):.4f} - 源材料与生成内容的相关性")
        else:
            lines.append("无RAGAS评估结果")
        lines.append("")
        
        # 2. 内容分析结果
        lines.append("2. 内容分析结果")
        lines.append("-" * 30)
        content_analysis = results.get("content_analysis", {})
        if content_analysis:
            lines.append(f"总句子数: {content_analysis.get('total_sentences', 0)}")
            lines.append(f"准确句子数: {content_analysis.get('accurate_sentences', 0)}")
            lines.append(f"AI幻想内容数: {content_analysis.get('hallucination_count', 0)}")
            lines.append(f"准确率: {content_analysis.get('accuracy', 0):.4f}")
            lines.append("")
            
            # AI幻想内容
            hallucinations = content_analysis.get("hallucinations", [])
            if hallucinations:
                lines.append("AI幻想内容详情:")
                for i, hallu in enumerate(hallucinations):
                    lines.append(f"  {i+1}. {hallu['text']}")
                    lines.append(f"     位置: {hallu['position']}")
                    lines.append(f"     置信度: {hallu['confidence']:.4f}")
                lines.append("")
        else:
            lines.append("无内容分析结果")
        lines.append("")
        
        # 3. 出处分析
        lines.append("3. 出处分析")
        lines.append("-" * 30)
        source_attributions = results.get("source_attributions", [])
        if source_attributions:
            for i, attr in enumerate(source_attributions):
                lines.append(f"{i+1}. 生成内容: {attr['generated_text']}")
                for source in attr["sources"]:
                    lines.append(f"     来源类型: {source['source_type']}")
                    lines.append(f"     来源路径: {source['source_path']}")
                    lines.append(f"     相似度: {source['similarity']:.4f}")
                    if "page" in source:
                        lines.append(f"     页码: {source['page']}")
                lines.append("")
        else:
            lines.append("无出处分析结果")
        lines.append("")
        
        # 4. 其他信息
        lines.append("4. 其他信息")
        lines.append("-" * 30)
        if "processing_time" in results:
            lines.append(f"处理时间: {results['processing_time']:.2f}秒")
        if "plot_path" in results:
            lines.append(f"图形保存路径: {results['plot_path']}")
        
        return "\n".join(lines)
    
    def format_results(self, results: Dict, format_type="brief") -> str:
        """根据指定格式类型格式化结果"""
        if format_type == "json":
            return self.format_json(results)
        elif format_type == "brief":
            return self.format_brief(results)
        elif format_type == "detailed":
            return self.format_detailed(results)
        else:
            raise ValueError(f"不支持的格式类型: {format_type}")
    
    def write_to_file(self, results: Dict, file_path: str, format_type="json") -> None:
        """将结果写入文件"""
        formatted_result = self.format_results(results, format_type)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(formatted_result)
    
    def print_results(self, results: Dict, format_type="brief") -> None:
        """打印结果到控制台"""
        formatted_result = self.format_results(results, format_type)
        print(formatted_result)