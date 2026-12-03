import { ConversationLoader } from "@/components/chat/conversation-loader"

export default async function ConversationPage({
  params,
}: {
  params: Promise<{ conversationId: string }>
}) {
  const { conversationId } = await params
  return <ConversationLoader conversationId={conversationId} />
}
