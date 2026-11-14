#include "Node_FC.h"

Node_FC::Node_FC()
{
	edgeID = 1;
	nextAddress = NULL;
	lastAddress = NULL;
	arenaIdx = -1;
}

// scale 形参仅为兼容原签名保留; 原 15 项 nodeMat 的计算已移至
// FLED::calcNodeMat(GetArcMat 累加弧段拟合矩阵时按需调用)。
Node_FC::Node_FC(int x, int y, int scale)
{
	Location.x = x; Location.y = y;
	edgeID = 1;
	nextAddress = NULL;
	lastAddress = NULL;
	arenaIdx = -1;
}
