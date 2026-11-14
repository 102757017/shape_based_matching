#pragma once

#include <opencv2/opencv.hpp>

#define PIXEL_SCALE 100 //数据尺寸，用于提高数值精度

#define MAT_NUMBER 15   //一个6*6矩阵可以用15个参数表示

/* 轮廓节点(瘦身版, 见 docs/ellipse_compare_report.md 第 9 节):
 *
 * 上游 Node_FC 里还存有 nodeMat[15](单像素拟合矩阵)与 nodesMat[15](沿链前缀和),
 * 共 240 Byte —— 272 Byte/节点的大数组按 dCOLS 行距分布(1080p 行距 ~480KB),
 * 追踪每一步都要跨行拖缓存线, 是 findContours 占全流程 40~50% 的主因。
 *
 * 实测消费面后做了瘦身: nodeMat 只被前缀和读写, nodesMat 只被 GetArcMat
 * (弧段端点前缀差)与 clockwiseContour(端点交换)消费。两个数组整体移出本类:
 *   - nodeMat 由 FLED::calcNodeMat(x,y) 按需求值(表达式逐位一致);
 *   - nodesMat 的前缀表由 findContour 在轮廓追踪结束后沿点列"按原累加次序"
 *     补算进 FLED::_prefix_arena(逐位一致), 本类只存 arenaIdx 索引。
 * 追踪因此只写链接三元组(32B/节点), 1080p 分配由 ~550MB 降到 ~65MB。
 */
class Node_FC
{
public:
	Node_FC();
	Node_FC(int x, int y, int scale);
	cv::Point Location;
	Node_FC *nextAddress;// the address of the next point
	Node_FC *lastAddress;// the address of the last point
	int edgeID;
	// 该节点 15 元素前缀和块在 FLED::_prefix_arena 里的起始下标;
	// 追踪时先置 -1, 轮廓存活(T_edge_num 通过)后由补算步骤写入真实值。
	// 仅 GetArcMat(弧段端点)与 clockwiseContour(端点交换)读取。
	int arenaIdx;

public://Some Linking Functions
	inline void nextIs(Node_FC *next_dot)// Link to the next point
	{
		if (next_dot != NULL)
		{
			nextAddress = next_dot;
			next_dot->lastAddress = this;
			next_dot->edgeID = this->edgeID + 1;
		}
		else
		{
			nextAddress = NULL;
		}
	}
	inline void lastIs(Node_FC *last_dot)// Link to the last point
	{
		if (last_dot != NULL)
		{
			lastAddress = last_dot;
			last_dot->nextAddress = this;
			last_dot->edgeID = this->edgeID - 1;
		}
		else
		{
			lastAddress = NULL;
		}
	}
	inline void setFirst()
	{
		lastAddress = NULL;
		nextAddress = NULL;
		edgeID = 1;
	}

};
