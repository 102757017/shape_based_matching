#include "FLED.h"

void FLED::findContours(uchar *_edge)
{
	const int clockWise[8][2] = { { 0,1 },{ 1,0 },{ 0,-1 },{ -1,0 },{ -1,1 },{ 1,1 },{ 1,-1 },{ -1,-1 } };
	const int anticlockWise[8][2] = { { 0,-1 },{ 1,0 },{ 0,1 },{ -1,0 },{ -1,-1 },{ 1,-1 },{ 1,1 },{ -1,1 } };
	int idx_first = (iROWS - 1)*iCOLS;

	for (int i = 0; i < iCOLS; i++)
	{
		_edge[i] = 0;
		_edge[idx_first + i] = 0;
	}
	for (int i = 1; i < iROWS - 1; i++)
	{
		_edge[i*iCOLS] = 0;
		_edge[i*iCOLS + iCOLS - 1] = 0;
	}
	for (int i = 1; i < iROWS; i++)
	{
		idx_first = i*iCOLS;
		for (int j = 1; j < iCOLS; j++)
		{
			if (_edge[idx_first + j])
			{
				_edge[idx_first + j] = 0;
				if (_edge[idx_first + iCOLS + j - 1] && _edge[idx_first + iCOLS + j] && _edge[idx_first + iCOLS + j + 1])
					continue;
				else
				{
					findContour(clockWise, anticlockWise, _edge, i, j);
				}
			}
		}
	}
}


void FLED::BoldEdge(uchar *_edge, const vector< vector<Point> > &edge_Contours)
{
	const uchar matBold[9] = { 1,2,3,11,12,13,21,22,23 };
	//const uchar matBold[9] = { 12,12,12,12,12,12,12,12,12 };
	int numContours = int(edge_Contours.size());
	int x, y, idx, idx_i;
	for (int i = 0; i < numContours; i++)
	{
		idx_i = int(edge_Contours[i].size());
		for (int j = 0; j < idx_i; j++)
		{
			idx = edge_Contours[i][j].x*iCOLS + edge_Contours[i][j].y;
			for (int k = 0; k < 9; k++)
			{
				x = matBold[k] / 10; y = matBold[k] - 10 * x;
				x -= 1, y -= 2;
				_edge[idx + x*iCOLS + y] = matBold[k];
			}
		}
	}
}



void FLED::findContour(const int Wise[8][2], const int antiWise[8][2], uchar *Edge, int x, int y)
{
	bool isEnd;
	int find_x, find_y;
	int move_x = x, move_y = y;
	oneContour.clear(); oneContourOpp.clear();
	oneContour.push_back(Point(x, y));
	int idxdMove = dIDX(x, y), idxiMove = iIDX(x, y), idxdFind, idxiFind;
	// 瘦身后 Location 不再由构造函数预填, 改为追踪时对每个入链节点就地写入
	// (每个轮廓像素恰好被访问一次: 作为种子 / 顺向接受 / 逆向接受)
	data[idxdMove].Location = Point(x, y);
	data[idxdMove].arenaIdx = -1;  // 存活轮廓稍后由前缀补算写入真实下标
	data[idxdMove].setFirst();
	while (1)
	{
		isEnd = true;
		idxiMove = iIDX(move_x, move_y);
		for (int i = 0; i < 8; i++)
		{
			find_x = move_x + Wise[i][0];
			find_y = move_y + Wise[i][1];
			idxiFind = iIDX(find_x, find_y);
			if (Edge[idxiFind])
			{
				Edge[idxiFind] = 0;
				isEnd = false;
				idxdMove = dIDX(move_x, move_y);
				idxdFind = dIDX(find_x, find_y);
				data[idxdFind].Location = Point(find_x, find_y);
				data[idxdFind].arenaIdx = -1;
				(data + idxdMove)->nextIs(data + idxdFind);
				move_x = find_x; move_y = find_y;
				oneContour.push_back(Point(move_x, move_y));
				break;
			}
		}
		if (isEnd)
		{
			idxdMove = dIDX(move_x, move_y);
			(data + idxdMove)->nextIs(NULL);
			break;
		}
	}
	move_x = oneContour[0].x; move_y = oneContour[0].y;
	while (1)
	{
		isEnd = true;
		idxiMove = iIDX(move_x, move_y);
		for (int i = 0; i < 8; i++)
		{
			find_x = move_x + antiWise[i][0];
			find_y = move_y + antiWise[i][1];
			idxiFind = iIDX(find_x, find_y);
			if (Edge[idxiFind])
			{
				Edge[idxiFind] = 0;
				isEnd = false;
				idxdMove = dIDX(move_x, move_y);
				idxdFind = dIDX(find_x, find_y);
				data[idxdFind].Location = Point(find_x, find_y);
				data[idxdFind].arenaIdx = -1;
				(data + idxdMove)->lastIs(data + idxdFind);
				move_x = find_x; move_y = find_y;
				oneContourOpp.push_back(Point(move_x, move_y));
				break;
			}
		}
		if (isEnd)
		{
			idxdMove = dIDX(move_x, move_y);
			(data + idxdMove)->lastIs(NULL);
			break;
		}
	}
	if (oneContour.size() + oneContourOpp.size() > _T_edge_num)
	{
		// 前缀和补算: 沿点列"按原 nextIs/lastIs 的累加次序"写入帧级 arena,
		// 与上游追踪时散写节点数组逐位一致(同一运算序列)。必须在
		// oneContourOpp 原地反转之前做 —— 反转会打乱原追踪次序。
		//   顺向段: prefix[k] = prefix[k-1] + nodeMat[k]   (原 nextIs)
		//   逆向段: prefix[k] = prefix[k-1] - nodeMat[k]   (原 lastIs)
		const int cw_len = (int)oneContour.size(), ccw_len = (int)oneContourOpp.size();
		const int base = _prefix_arena_used;
		const int need = base + (cw_len + ccw_len) * MAT_NUMBER;
		if ((int)_prefix_arena.size() < need)
			_prefix_arena.resize(need);   // 罕见路径(首帧/更大图幅), 只在容量不足时发生
		_prefix_arena_used = need;
		double running[MAT_NUMBER], node_mat[MAT_NUMBER];
		{
			const Point &sp = oneContour[0];
			const int seed_idx = dIDX(sp.x, sp.y);
			data[seed_idx].arenaIdx = base;
			calcNodeMat(sp.x, sp.y, running);  // setFirst: prefix(seed) = nodeMat(seed)
			for (int j = 0; j < MAT_NUMBER; j++)
				_prefix_arena[base + j] = running[j];
		}
		for (int k = 1; k < cw_len; k++)
		{
			const Point &p = oneContour[k];
			const int blk = base + k * MAT_NUMBER;
			data[dIDX(p.x, p.y)].arenaIdx = blk;
			calcNodeMat(p.x, p.y, node_mat);
			for (int j = 0; j < MAT_NUMBER; j++)
			{
				running[j] += node_mat[j];
				_prefix_arena[blk + j] = running[j];
			}
		}
		{
			// 逆向段从种子的前缀出发(lastIs 的 `this` 首步是种子)
			const Point &sp = oneContour[0];
			calcNodeMat(sp.x, sp.y, running);
			for (int k = 0; k < ccw_len; k++)
			{
				const Point &p = oneContourOpp[k];
				const int blk = base + (cw_len + k) * MAT_NUMBER;
				data[dIDX(p.x, p.y)].arenaIdx = blk;
				calcNodeMat(p.x, p.y, node_mat);
				for (int j = 0; j < MAT_NUMBER; j++)
				{
					running[j] -= node_mat[j];
					_prefix_arena[blk + j] = running[j];
				}
			}
		}

		if (oneContourOpp.size() > 0)
		{
			Point temp;
			for (int i = 0; i < (oneContourOpp.size() + 1) / 2; i++)
			{
				temp = oneContourOpp[i];
				oneContourOpp[i] = oneContourOpp[oneContourOpp.size() - 1 - i];
				oneContourOpp[oneContourOpp.size() - 1 - i] = temp;
			}
			oneContourOpp.insert(oneContourOpp.end(), oneContour.begin(), oneContour.end());
			edgeContours.push_back(oneContourOpp);
		}
		else
			edgeContours.push_back(oneContour);
	}
}