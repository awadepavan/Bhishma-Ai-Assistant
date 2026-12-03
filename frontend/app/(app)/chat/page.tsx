import { ChatView } from "@/components/chat/chat-view"

export const metadata = { title: "Bhishma" }

/**
 * A new conversation.
 *
 * Nothing is created on the backend until the first message is sent; the URL
 * then becomes `/chat/{id}` without a remount.
 */
export default function NewChatPage() {
  return <ChatView />
}
