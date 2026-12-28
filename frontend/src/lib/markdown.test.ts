import test from 'node:test'
import assert from 'node:assert/strict'
import { renderMarkdown } from './markdown.ts'

test('renders unordered list with bold labels (screenshot case)', () => {
  const md = [
    '玄武门之变发生于626年：',
    '',
    '- **朝代**: 唐',
    '- **类别**: 政治',
    '- **影响**: 李世民登基为唐太宗，开启了贞观之治。',
  ].join('\n')
  const html = renderMarkdown(md)
  assert.match(html, /<p>玄武门之变发生于626年：<\/p>/)
  assert.match(html, /<ul>/)
  assert.match(html, /<li><strong>朝代<\/strong>: 唐<\/li>/)
  assert.match(html, /<li><strong>类别<\/strong>: 政治<\/li>/)
  assert.match(html, /<li><strong>影响<\/strong>: 李世民登基为唐太宗，开启了贞观之治。<\/li>/)
  assert.match(html, /<\/ul>/)
})

test('renders headings, ordered lists, emphasis, strike, inline code, blockquote, and hr', () => {
  const md = [
    '# 一级标题',
    '### 三级标题',
    '1. 第一点',
    '2. 第二点 *斜体* ~~删除~~ `code <tag>`',
    '> 引用内容',
    '---',
  ].join('\n')
  const html = renderMarkdown(md)
  assert.match(html, /<h1>一级标题<\/h1>/)
  assert.match(html, /<h3>三级标题<\/h3>/)
  assert.match(html, /<ol>/)
  assert.match(html, /<li>第一点<\/li>/)
  assert.match(html, /<li>第二点 <em>斜体<\/em> <del>删除<\/del> <code>code &lt;tag&gt;<\/code><\/li>/)
  assert.match(html, /<blockquote><p>引用内容<\/p><\/blockquote>/)
  assert.match(html, /<hr \/>/)
})

test('renders fenced code blocks including unclosed streaming blocks', () => {
  const closed = '```go\nfmt.Println("<ok>")\n```'
  const htmlClosed = renderMarkdown(closed)
  assert.match(htmlClosed, /<pre><code class="language-go">fmt\.Println\(&quot;&lt;ok&gt;&quot;\)<\/code><\/pre>/)

  const streaming = '```python\nprint("hello")'
  const htmlStreaming = renderMarkdown(streaming)
  assert.match(htmlStreaming, /<pre><code class="language-python">print\(&quot;hello&quot;\)<\/code><\/pre>/)
})

test('renders GFM tables', () => {
  const md = [
    '| 朝代 | 起止年份 |',
    '| --- | --- |',
    '| 唐 | 618—907 |',
    '| 宋 | 960—1279 |',
  ].join('\n')
  const html = renderMarkdown(md)
  assert.match(html, /<table>/)
  assert.match(html, /<th>朝代<\/th><th>起止年份<\/th>/)
  assert.match(html, /<td>唐<\/td><td>618—907<\/td>/)
  assert.match(html, /<td>宋<\/td><td>960—1279<\/td>/)
})

test('escapes raw HTML and blocks unsafe link protocols (XSS protection)', () => {
  const xss = '<script>alert(1)</script> <img src=x onerror="alert(2)"> [ok](https://example.com) [bad](javascript:alert(3)) [data](data:text/html,hi)'
  const html = renderMarkdown(xss)
  assert.doesNotMatch(html, /<script/i)
  assert.doesNotMatch(html, /<img/i)
  assert.doesNotMatch(html, /href\s*=\s*["']?javascript:/i)
  assert.doesNotMatch(html, /href\s*=\s*["']?data:/i)
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/)
  assert.match(html, /<a href="https:\/\/example\.com" target="_blank" rel="noopener noreferrer">ok<\/a>/)
})

test('does not turn bold/italic markers inside inline code into tags', () => {
  const html = renderMarkdown('示例：`**not bold**` 和 **真粗体**')
  assert.match(html, /<code>\*\*not bold\*\*<\/code>/)
  assert.match(html, /<strong>真粗体<\/strong>/)
})
