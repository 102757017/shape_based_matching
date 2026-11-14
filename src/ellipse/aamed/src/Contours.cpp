#include "FLED.h"
#include <opencv2/core.hpp>
#include <cstdlib>

// 只走路径不写 data[] 的轮廓追踪(供 findContoursTiled 使用)。
// 路径跟随逻辑与串行 findContour 完全一致(同样的 8 邻域顺/逆时针次序), 但:
//   - 不做任何 data[] 链接写入(链可由点列唯一重建, 见 findContoursTiled 后处理);
//   - 不做前缀和补算、不压 edgeContours, 只输出合并点列。
// 调用方保证 Edge 是该线程的私有副本, x/y 为种子坐标。
void FLED::findContourPath(const int Wise[8][2], const int antiWise[8][2], uchar *Edge,
                           int x, int y, vector<Point> &out_list,
                           vector<Point> &scratch_cw, vector<Point> &scratch_ccw)
{
	scratch_cw.clear();
	scratch_ccw.clear();
	scratch_cw.push_back(Point(x, y));
	int move_x = x, move_y = y;
	while (1)
	{
		bool isEnd = true;
		for (int i = 0; i < 8; i++)
		{
			int find_x = move_x + Wise[i][0];
			int find_y = move_y + Wise[i][1];
			int idxiFind = iIDX(find_x, find_y);
			if (Edge[idxiFind])
			{
				Edge[idxiFind] = 0;
				isEnd = false;
				move_x = find_x; move_y = find_y;
				scratch_cw.push_back(Point(move_x, move_y));
				break;
			}
		}
		if (isEnd)
			break;
	}
	move_x = scratch_cw[0].x; move_y = scratch_cw[0].y;
	while (1)
	{
		bool isEnd = true;
		for (int i = 0; i < 8; i++)
		{
			int find_x = move_x + antiWise[i][0];
			int find_y = move_y + antiWise[i][1];
			int idxiFind = iIDX(find_x, find_y);
			if (Edge[idxiFind])
			{
				Edge[idxiFind] = 0;
				isEnd = false;
				move_x = find_x; move_y = find_y;
				scratch_ccw.push_back(Point(move_x, move_y));
				break;
			}
		}
		if (isEnd)
			break;
	}
	if (scratch_cw.size() + scratch_ccw.size() <= _T_edge_num)
		return;  // 与串行一致: 短轮廓不进 edgeContours
	// 合并 = 反转(ccw) + cw, 与串行 findContour 的入表形式一致
	const int opp_len = (int)scratch_ccw.size();
	for (int i = 0; i < (opp_len + 1) / 2; i++)
	{
		Point temp = scratch_ccw[i];
		scratch_ccw[i] = scratch_ccw[opp_len - 1 - i];
		scratch_ccw[opp_len - 1 - i] = temp;
	}
	out_list = scratch_ccw;
	out_list.insert(out_list.end(), scratch_cw.begin(), scratch_cw.end());
}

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
// findContours 的 tile 并行变体(见 FLED.h 注释)。
// 并行阶段无共享写(每条纹一份私有边图副本, 只扫自己的行区间), 结果确定;
// 串行后处理按条纹顺序重建 data[] 链与前缀 arena, 并用像素归属图裁掉
// 跨纹重复子链(先到先得, 保证每个节点只属于一条链)。
void FLED::findContoursTiled(uchar *_edge)
{
	int R = cv::getNumThreads();
	if (R < 1) R = 1;
	if (R > 8) R = 8;
	// 调参开关: 条纹数覆盖(排查负载均衡/内存带宽用)
	if (const char *env_r = std::getenv("SBM_AAMED_TILED_R"))
	{
		int req = std::atoi(env_r);
		if (req >= 1) R = req;
	}
	const int scan_rows = iROWS - 1;           // 串行扫描范围 [1, iROWS)
	while (R > 1 && scan_rows / R < 32)        // 条纹过薄失去意义
		--R;
	if (R <= 1)
	{
		findContours(_edge);                   // 退化回串行, 行为一致
		return;
	}

	if ((int)_tiled_edge_buf.size() != R)
		_tiled_edge_buf.resize(R);
	if ((int)_tiled_claim.size() < iROWS * iCOLS)
		_tiled_claim.assign((size_t)iROWS * iCOLS, -1);
	const int claim_frame = ++_tiled_claim_frame;

	std::vector< std::vector< std::vector<Point> > > stripe_contours(R);
	cv::parallel_for_(cv::Range(0, R), [&](const cv::Range &rng) {
		for (int s = rng.start; s < rng.end; ++s)
		{
			const int r0 = 1 + (int)((long long)scan_rows * s / R);
			const int r1 = 1 + (int)((long long)scan_rows * (s + 1) / R);
			std::vector<uchar> &priv = _tiled_edge_buf[s];
			if ((int)priv.size() < (iROWS + 1) * iCOLS)
				priv.resize((size_t)(iROWS + 1) * iCOLS);
			memcpy(priv.data(), _edge, sizeof(uchar) * iROWS * iCOLS);
			memset(priv.data() + (size_t)iROWS * iCOLS, 0, iCOLS);  // 哨兵行: 定义串行版末行的越界邻域读为 0
			// 边界置零(与串行一致)
			for (int j = 0; j < iCOLS; j++)
			{
				priv[j] = 0;
				priv[(size_t)(iROWS - 1)*iCOLS + j] = 0;
			}
			for (int i = 1; i < iROWS - 1; i++)
			{
				priv[(size_t)i*iCOLS] = 0;
				priv[(size_t)i*iCOLS + iCOLS - 1] = 0;
			}

			static const int clockWise[8][2] = { { 0,1 },{ 1,0 },{ 0,-1 },{ -1,0 },{ -1,1 },{ 1,1 },{ 1,-1 },{ -1,-1 } };
			static const int anticlockWise[8][2] = { { 0,-1 },{ 1,0 },{ 0,1 },{ -1,0 },{ -1,-1 },{ 1,-1 },{ 1,1 },{ -1,1 } };
			auto &my_contours = stripe_contours[s];
			std::vector<Point> out, scratch_cw, scratch_ccw;
			for (int i = r0; i < r1; i++)
			{
				size_t idx_first = (size_t)i * iCOLS;
				for (int j = 1; j < iCOLS; j++)
				{
					if (priv[idx_first + j])
					{
						priv[idx_first + j] = 0;
						if (priv[idx_first + iCOLS + j - 1] && priv[idx_first + iCOLS + j] && priv[idx_first + iCOLS + j + 1])
							continue;
						findContourPath(clockWise, anticlockWise, priv.data(), i, j, out, scratch_cw, scratch_ccw);
						if (!out.empty())
						{
							my_contours.push_back(out);
							out.clear();
						}
					}
				}
			}
		}
	});

	// 串行后处理: 按条纹顺序处理各轮廓
	//   1) 像素归属裁决: 跨纹重复子链整条丢弃(其像素已被更早条纹的轮廓认领);
	//   2) 幸存轮廓重建 data[] 链 —— 链接可由点列唯一重建:
	//      next = list[i+1], last = list[i-1], edgeID = i+1, 与追踪时的
	//      nextIs/lastIs 链序一致;
	//   3) 前缀 arena 单次 + 游走(tile 模式下自洽即可, 非位等价来源之一)。
	//      2)/3) 按轮廓完全独立(归属裁决保证像素唯一), 先串行分配 arena 基址,
	//      再按轮廓并行重建 —— 归属裁决与基址分配都是纯计数, 串行开销可忽略。
	std::vector< std::vector<Point> * > tasks;
	std::vector<int> task_bases;
	{
		int total_need = _prefix_arena_used;
		for (int s = 0; s < R; s++)
		{
			for (auto &lst : stripe_contours[s])
			{
				bool any_claimed = false;
				for (auto &p : lst)
				{
					if (_tiled_claim[dIDX(p.x, p.y)] == claim_frame)
					{
						any_claimed = true;
						break;
					}
				}
				if (any_claimed)
					continue;   // 跨纹重复子链: 全部像素已被更早条纹认领, 整条丢弃
				// 认领必须在本串行循环内写回: 若推迟到并行重建阶段, 两个幸存轮廓
				// 共享像素时(边缘分叉路径可能)会同时改写同一个 Node_FC, 链被改坏后
				// 下游 clockwiseContour 沿坏链走到 NULL 直接段错误
				for (auto &p : lst)
					_tiled_claim[dIDX(p.x, p.y)] = claim_frame;
				total_need += (int)lst.size() * MAT_NUMBER;
				tasks.push_back(&lst);
				task_bases.push_back(total_need - (int)lst.size() * MAT_NUMBER);
			}
		}
		if ((int)_prefix_arena.size() < total_need)
			_prefix_arena.resize(total_need);
		_prefix_arena_used = total_need;
	}
	cv::parallel_for_(cv::Range(0, (int)tasks.size()), [&](const cv::Range &rng) {
		for (int t = rng.start; t < rng.end; ++t)
		{
			std::vector<Point> &lst = *tasks[t];
			const int base = task_bases[t];
			const int L = (int)lst.size();
			Node_FC *prev = NULL;
			double running[MAT_NUMBER], node_mat[MAT_NUMBER];
			for (int i = 0; i < L; i++)
			{
				const Point &p = lst[i];
				Node_FC &nd = data[dIDX(p.x, p.y)];
				nd.Location = p;
				nd.edgeID = i + 1;
				nd.lastAddress = prev;
				if (prev)
					prev->nextAddress = &nd;
				nd.arenaIdx = base + i * MAT_NUMBER;
				calcNodeMat(p.x, p.y, node_mat);
				for (int j = 0; j < MAT_NUMBER; j++)
				{
					running[j] = (i == 0) ? node_mat[j] : running[j] + node_mat[j];
					_prefix_arena[base + i * MAT_NUMBER + j] = running[j];
				}
				prev = &nd;
			}
			prev->nextAddress = NULL;
		}
	});
	// 只入幸存轮廓(tasks 已按条纹顺序排列); 被归属裁决丢弃的重复子链没有
	// 重建链(节点还是跨帧残留值), 绝不能进 edgeContours —— 否则下游
	// clockwiseContour 沿残留链翻转直接段错误
	for (auto *plst : tasks)
	{
		edgeContours.push_back(*plst);
	}
}
