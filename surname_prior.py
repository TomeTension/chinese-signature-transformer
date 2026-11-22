"""Bounded surname preference for inputs known to be Chinese names."""
import numpy as np


# Single surnames in the existing project vocabulary, kept for the legacy error audit.
PROJECT_SINGLE = (
    '王李张刘陈杨黄赵吴周徐孙马朱胡林郭何高罗郑梁谢宋唐许邓韩曹彭曾肖萧田董袁潘于蒋蔡'
    '余杜叶程魏苏吕丁任卢姚沈钟姜崔谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯'
    '龙史陶黎贺顾毛郝龚邵万钱戴严莫孔向汤常武乔施冯冉聂洪邢易温文齐康颜纪蓝童俞章葛柏'
)
PROJECT_COMPOUND = frozenset('欧阳 司马 上官 诸葛 令狐 东方 皇甫 宇文 慕容 南宫 司徒 独孤 公孙 司空 左丘 闻人 夏侯 赫连 端木'.split())

# Ministry of Education, 2011 Language Situation Report, corpus surname list.
# https://www.moe.gov.cn/jyb_xwfb/xw_fbh/moe_2606/s6193/s6492/s6494/201201/t20120109_136627.html
REPORT_SINGLE = frozenset(
    '李王张陈刘杨周黄吴赵孙马胡徐郭林朱金郑高何宋罗梁谢姚韩冯许邓曹丁蔡蒋于杜叶唐温沈彭袁姜余潘万苏曾董汪'
    '鲁范田陆白方贾肖谭崔雷吕石钟任韦康卢江牛魏程孟安廖夏戴邵龙钱齐秦毛汤邱洪乔俞华莫梅熊薛穆易侯尹顾段傅'
)
# Ministry of Public Security, 2021 National Name Report, compound surname examples.
# https://gat.hunan.gov.cn/gat/jwgk/jwzx/gabyw/202201/t20220126_22471460.html
REPORT_COMPOUND = frozenset('欧阳 上官 皇甫 令狐 诸葛 司徒 司马 申屠 夏侯 贺兰 完颜 慕容 尉迟 长孙'.split())
SINGLE = frozenset(PROJECT_SINGLE) | REPORT_SINGLE
COMPOUND = PROJECT_COMPOUND | REPORT_COMPOUND
SURNAME_STRENGTH = 2.0


class SurnamePrior:
    def __init__(self, alphabet):
        ids = {char: index for index, char in enumerate(alphabet)}
        self.single = frozenset(SINGLE & ids.keys())
        self.compound = frozenset(name for name in COMPOUND if all(char in ids for char in name))
        self.single_indices = np.array([ids[name] for name in sorted(self.single)], dtype=np.intp)
        pairs = [(ids[name[0]], ids[name[1]]) for name in sorted(self.compound)]
        self.compound_indices = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)

    def matches(self, text):
        # A surname must leave at least one character for the given name.
        return ((len(text) >= 2 and text[0] in self.single)
                or (len(text) >= 3 and text[:2] in self.compound))

    def rerank(self, candidates, strength):
        return max(candidates, key=lambda item: item[1] + strength * self.matches(item[0]))[0]

    def rescore_glyphs(self, scores, strength):
        selected = scores.argmax(axis=1)
        if not strength or len(selected) < 2:
            return selected
        first, second = selected[:2]
        best = scores[0, first] + scores[1, second]
        if self.single_indices.size:
            known = self.single_indices[scores[0, self.single_indices].argmax()]
            score = scores[0, known] + scores[1, second] + strength
            if score > best:
                selected[0] = known
                best = score
        if len(selected) >= 3 and self.compound_indices.size:
            left, right = self.compound_indices.T
            pair_scores = scores[0, left] + scores[1, right] + strength
            index = pair_scores.argmax()
            if pair_scores[index] > best:
                selected[:2] = self.compound_indices[index]
        return selected
