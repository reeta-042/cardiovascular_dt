import React from 'react';
import { Linking, ScrollView, Text, View, type TextStyle } from 'react-native';
import { colors, fonts, spacing, typography } from '../theme';

type MarkdownTextProps = {
  text?: string | null;
  variant?: keyof typeof typography;
  color?: string;
  style?: TextStyle;
};

export function MarkdownText({
  text,
  variant = 'body',
  color = colors.ink,
  style,
}: MarkdownTextProps) {
  if (!text?.trim()) return null;

  const baseStyle = [typography[variant], { color }, style] as const;
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  let paragraph: string[] = [];
  let code: string[] | null = null;
  let table: string[] = [];

  const flushParagraph = () => {
    if (!paragraph.length) return;
    const content = paragraph.join('\n').replace(/ {2,}\n/g, '\n');
    blocks.push(
      <Text key={'p-' + String(blocks.length)} style={baseStyle}>
        <InlineMarkdown text={content} color={color} />
      </Text>,
    );
    paragraph = [];
  };

  const flushTable = () => {
    if (!table.length) return;
    const rows = table
      .filter((line) => !isTableDivider(line))
      .map((line) => splitTableRow(line));
    blocks.push(
      <ScrollView
        key={'table-' + String(blocks.length)}
        horizontal
        showsHorizontalScrollIndicator
        style={{ marginVertical: spacing.xs }}
      >
        <View style={{ borderWidth: 1, borderColor: colors.line, borderRadius: 10, overflow: 'hidden' }}>
          {rows.map((row, rowIndex) => (
            <View
              key={'row-' + String(rowIndex)}
              style={{
                flexDirection: 'row',
                backgroundColor: rowIndex === 0 ? colors.surfaceAlt : colors.surface,
                borderTopWidth: rowIndex === 0 ? 0 : 1,
                borderTopColor: colors.line,
              }}
            >
              {row.map((cell, cellIndex) => (
                <View
                  key={'cell-' + String(cellIndex)}
                  style={{
                    width: 148,
                    paddingHorizontal: 10,
                    paddingVertical: 8,
                    borderLeftWidth: cellIndex === 0 ? 0 : 1,
                    borderLeftColor: colors.line,
                  }}
                >
                  <Text
                    style={[
                      typography.small,
                      { color, fontFamily: rowIndex === 0 ? fonts.semibold : fonts.regular },
                    ]}
                  >
                    <InlineMarkdown text={cell} color={color} />
                  </Text>
                </View>
              ))}
            </View>
          ))}
        </View>
      </ScrollView>,
    );
    table = [];
  };

  const flushAll = () => {
    flushParagraph();
    flushTable();
  };

  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    const trimmed = line.trim();

    if (code) {
      if (/^```/.test(trimmed)) {
        blocks.push(
          <View
            key={'code-' + String(blocks.length)}
            style={{
              backgroundColor: colors.surfaceSunken,
              borderRadius: 10,
              padding: spacing.md,
              marginVertical: spacing.xs,
            }}
          >
            <Text style={{ color, fontFamily: 'monospace', fontSize: 12, lineHeight: 18 }}>
              {code.join('\n')}
            </Text>
          </View>,
        );
        code = null;
      } else {
        code.push(line);
      }
      continue;
    }

    if (/^```/.test(trimmed)) {
      flushAll();
      code = [];
      continue;
    }

    if (isTableRow(trimmed)) {
      flushParagraph();
      table.push(trimmed);
      continue;
    }
    if (table.length && trimmed && !isTableDivider(trimmed)) {
      flushTable();
    }

    if (!trimmed) {
      flushAll();
      continue;
    }

    const heading = /^(#{1,4})\s+(.+)$/.exec(trimmed);
    if (heading) {
      flushAll();
      const headingStyle = heading[1].length === 1
        ? { fontFamily: fonts.bold, fontSize: 20, lineHeight: 26 }
        : heading[1].length === 2
          ? { fontFamily: fonts.semibold, fontSize: 17, lineHeight: 23 }
          : { fontFamily: fonts.semibold, fontSize: 15, lineHeight: 21 };
      blocks.push(
        <Text
          key={'h-' + String(blocks.length)}
          style={[baseStyle, headingStyle, { marginTop: spacing.sm, marginBottom: spacing.xs }]}
        >
          <InlineMarkdown text={heading[2]} color={color} />
        </Text>,
      );
      continue;
    }

    if (/^\s*(---+|\*\*\*+|___+)\s*$/.test(line)) {
      flushAll();
      blocks.push(<View key={'hr-' + String(blocks.length)} style={{ height: 1, backgroundColor: colors.line, marginVertical: spacing.sm }} />);
      continue;
    }

    const listItem = /^\s*(?:([-+*])|(\d+)[.)])\s+(.+)$/.exec(line);
    if (listItem) {
      flushAll();
      blocks.push(
        <View key={'li-' + String(blocks.length)} style={{ flexDirection: 'row', marginBottom: 4, paddingLeft: spacing.xs }}>
          <Text style={[baseStyle, { width: 22, fontFamily: fonts.semibold }]}>
            {listItem[2] ? listItem[2] + '.' : '•'}
          </Text>
          <Text style={[baseStyle, { flex: 1 }]}>
            <InlineMarkdown text={listItem[3]} color={color} />
          </Text>
        </View>,
      );
      continue;
    }

    if (/^>\s?/.test(trimmed)) {
      flushAll();
      blocks.push(
        <View key={'quote-' + String(blocks.length)} style={{ borderLeftWidth: 3, borderLeftColor: colors.accent, paddingLeft: spacing.md, marginVertical: 3 }}>
          <Text style={[baseStyle, { fontStyle: 'italic' }]}>
            <InlineMarkdown text={trimmed.replace(/^>\s?/, '')} color={color} />
          </Text>
        </View>,
      );
      continue;
    }

    paragraph.push(line);
  }

  if (code) {
    blocks.push(
      <View key={'code-' + String(blocks.length)} style={{ backgroundColor: colors.surfaceSunken, borderRadius: 10, padding: spacing.md, marginVertical: spacing.xs }}>
        <Text style={{ color, fontFamily: 'monospace', fontSize: 12, lineHeight: 18 }}>{code.join('\n')}</Text>
      </View>,
    );
  }
  flushAll();

  return <View style={{ gap: spacing.xs }}>{blocks}</View>;
}

function isTableRow(line: string): boolean {
  return line.includes('|') && !isTableDivider(line);
}

function isTableDivider(line: string): boolean {
  return /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(line);
}

function splitTableRow(line: string): string[] {
  return line.replace(/^\|/, '').replace(/\|$/, '').split('|').map((cell) => cell.trim());
}

function InlineMarkdown({ text, color }: { text: string; color: string }) {
  const token = /(\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)|\*\*(.+?)\*\*|__(.+?)__|~~(.+?)~~|`([^`]+)`|\*(.+?)\*|_([^_]+)_)/g;
  const nodes: React.ReactNode[] = [];
  let cursor = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = token.exec(text))) {
    if (match.index > cursor) nodes.push(text.slice(cursor, match.index));
    const content = match[2] || match[4] || match[5] || match[6] || match[7] || match[8] || match[9];
    if (match[2]) {
      const url = match[3];
      nodes.push(
        <Text
          key={'md-' + String(key++)}
          accessibilityRole="link"
          style={{ color: colors.accent, textDecorationLine: 'underline' }}
          onPress={() => void Linking.openURL(url).catch(() => undefined)}
        >
          {content}
        </Text>,
      );
    } else if (match[4] || match[5]) {
      nodes.push(<Text key={'md-' + String(key++)} style={{ fontFamily: fonts.bold }}>{content}</Text>);
    } else if (match[6]) {
      nodes.push(<Text key={'md-' + String(key++)} style={{ textDecorationLine: 'line-through' }}>{content}</Text>);
    } else if (match[7]) {
      nodes.push(
        <Text key={'md-' + String(key++)} style={{ fontFamily: 'monospace', backgroundColor: colors.surfaceSunken }}>
          {content}
        </Text>,
      );
    } else {
      nodes.push(<Text key={'md-' + String(key++)} style={{ fontStyle: 'italic' }}>{content}</Text>);
    }
    cursor = token.lastIndex;
  }

  if (cursor < text.length) nodes.push(text.slice(cursor));
  return <>{nodes}</>;
}
